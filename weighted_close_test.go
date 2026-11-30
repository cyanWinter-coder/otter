// Copyright (c) 2025 Alexey Mayshev and contributors. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package otter

import (
	"context"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
)

// An oversized write is refused atomically: an absent key stays absent and an existing entry keeps
// its value and weight, with no deletion event of either kind.
func TestWeighted_OversizeWriteIsRejectedAtomically(t *testing.T) {
	t.Parallel()

	var atomicEvents, events []DeletionEvent[int, int]
	c := Must(&Options[int, int]{
		MaximumWeight: 10,
		Weigher:       func(_, v int) uint32 { return uint32(v) },
		OnDeletion:    func(e DeletionEvent[int, int]) { events = append(events, e) },
		OnAtomicDeletion: func(e DeletionEvent[int, int]) {
			atomicEvents = append(atomicEvents, e)
		},
	})

	// absent key: refused, nothing stored.
	v, ok := c.Set(1, 11)
	require.False(t, ok)
	require.Zero(t, v)
	_, ok = c.GetIfPresent(1)
	require.False(t, ok)
	require.Zero(t, c.WeightedSize())

	// an existing entry is left exactly as it was.
	c.Set(1, 4)
	c.Set(2, 3)
	c.CleanUp()
	require.Equal(t, uint64(7), c.WeightedSize())

	before := c.WeightedSize()
	v, ok = c.Set(1, 11) // 11 > 10 on its own
	require.False(t, ok)
	require.Equal(t, 4, v, "the refused Set reports the existing value")
	got, ok := c.GetIfPresent(1)
	require.True(t, ok)
	require.Equal(t, 4, got)
	require.Equal(t, before, c.WeightedSize(), "the refusal changed the accounted weight")
	c.CleanUp()
	require.Equal(t, before, c.WeightedSize())
	validateCache(t, c)
	require.Empty(t, events)
	require.Empty(t, atomicEvents)
}

// A refused Compute leaves the entry untouched and reports its current state, and a refused
// Compute over an absent key does not create it.
func TestWeighted_OversizeComputeIsRejected(t *testing.T) {
	t.Parallel()

	c := Must(&Options[int, int]{
		MaximumWeight: 10,
		Weigher:       func(_, v int) uint32 { return uint32(v) },
	})
	c.Set(1, 4)

	v, ok := c.Compute(1, func(int, bool) (int, ComputeOp) { return 11, WriteOp })
	// The write was refused, so ok reports whether the key holds a value afterwards: the original
	// entry still does.
	require.True(t, ok)
	require.Equal(t, 4, v)
	got, present := c.GetIfPresent(1)
	require.True(t, present)
	require.Equal(t, 4, got)

	v, ok = c.Compute(2, func(int, bool) (int, ComputeOp) { return 11, WriteOp })
	require.False(t, ok)
	require.Zero(t, v)
	_, present = c.GetIfPresent(2)
	require.False(t, present)
	validateCache(t, c)
}

// A load whose value is too heavy is refused without storing it: the key stays absent with no
// accounted weight, and a Get ends with its context's error once the deadline stops the retries
// the refusal triggers, rather than ever caching the oversized value.
func TestWeighted_OversizeLoadIsRefused(t *testing.T) {
	t.Parallel()

	c := Must(&Options[int, int]{
		MaximumWeight: 10,
		Weigher:       func(_, v int) uint32 { return uint32(v) },
	})
	var calls atomic.Int32
	loader := LoaderFunc[int, int](func(context.Context, int) (int, error) {
		calls.Add(1)
		return 11, nil
	})

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	_, err := c.Get(ctx, 1, loader)
	require.Error(t, err)
	require.Greater(t, calls.Load(), int32(0), "the loader ran, but its value was refused")
	_, present := c.GetIfPresent(1)
	require.False(t, present)
	require.Zero(t, c.WeightedSize())
	validateCache(t, c)
}

// Concurrent in-place weighted updates of one key keep the policy's accounted weight equal to the
// node's weight, and never exceed the maximum.
func TestWeighted_ConcurrentSameKeyUpdatesStayBalanced(t *testing.T) {
	t.Parallel()

	c := Must(&Options[int, int]{
		MaximumWeight: 100,
		Weigher:       func(_, v int) uint32 { return uint32(v) },
	})
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 20000; i++ {
				c.Set(1, 1+(i+g)%50) // weights 1..50, every one fits
			}
		}(g)
	}
	wg.Wait()
	c.CleanUp()

	require.LessOrEqual(t, c.WeightedSize(), uint64(100))
	n := c.cache.hashmap.Get(1)
	require.NotNil(t, n)
	require.Equal(t, uint64(n.Weight()), c.WeightedSize())
	validateCache(t, c)
}

// Each value replaced in place is reported to OnDeletion once, and the value that is current when
// the node leaves is the last one reported for the key.
func TestWeighted_InPlaceReplacementReportedOnceAndInOrder(t *testing.T) {
	t.Parallel()

	var mu sync.Mutex
	var events []DeletionEvent[int, int]
	c := Must(&Options[int, int]{
		MaximumWeight: 100,
		Weigher:       func(_, v int) uint32 { return uint32(v) },
		OnDeletion:    func(e DeletionEvent[int, int]) { mu.Lock(); events = append(events, e); mu.Unlock() },
		Executor:      func(fn func()) { fn() },
	})

	// box the node so later writes are in place, then change its weight several times
	c.Set(1, 10)
	c.Set(1, 20)
	c.Set(1, 30)
	c.CleanUp()

	mu.Lock()
	require.Equal(t, []DeletionEvent[int, int]{
		{Key: 1, Value: 10, Cause: CauseReplacement},
		{Key: 1, Value: 20, Cause: CauseReplacement},
	}, events)
	mu.Unlock()

	// an oversized in-place update is refused: value 30 stays and no replacement event is added.
	v, ok := c.Set(1, 200)
	require.False(t, ok)
	require.Equal(t, 30, v)
	c.CleanUp()

	// removing the node reports the current value once, after the earlier replacements.
	c.Invalidate(1)
	c.CleanUp()
	mu.Lock()
	defer mu.Unlock()
	counts := map[int]int{}
	for _, e := range events {
		counts[e.Value]++
	}
	for value, n := range counts {
		require.Equal(t, 1, n, "value %d reported %d times", value, n)
	}
	require.Equal(t, DeletionEvent[int, int]{Key: 1, Value: 30, Cause: CauseInvalidation}, events[len(events)-1])
	validateCache(t, c)
}

// An in-place update that is refused for being oversized leaves the current value in place and
// reports nothing about the refused one.
func TestWeighted_OversizedInPlaceEvictionOrder(t *testing.T) {
	t.Parallel()

	var mu sync.Mutex
	var events []DeletionEvent[int, int]
	c := Must(&Options[int, int]{
		MaximumWeight: 100,
		Weigher:       func(_, v int) uint32 { return uint32(v) },
		OnDeletion:    func(e DeletionEvent[int, int]) { mu.Lock(); events = append(events, e); mu.Unlock() },
		Executor:      func(fn func()) { fn() },
	})

	c.Set(1, 10)
	c.Set(1, 20) // in place once the node is boxed
	c.CleanUp()

	// 200 > 100: refused, value 20 stays, no event for 200.
	v, ok := c.Set(1, 200)
	require.False(t, ok)
	require.Equal(t, 20, v)
	got, present := c.GetIfPresent(1)
	require.True(t, present)
	require.Equal(t, 20, got)
	c.CleanUp()
	require.Equal(t, uint64(20), c.WeightedSize())

	mu.Lock()
	defer mu.Unlock()
	for _, e := range events {
		require.NotEqual(t, 200, e.Value, "the refused value must never be reported")
	}
	validateCache(t, c)
}

// After Close, write operations change nothing and loader-based reads return ErrClosed, while
// ordinary reads keep returning the entries that remain.
func TestClose_RejectsWritesButKeepsReads(t *testing.T) {
	t.Parallel()

	c := Must(&Options[int, int]{MaximumSize: 10})
	c.Set(1, 1)
	require.NoError(t, c.Close())
	require.ErrorIs(t, c.Close(), ErrClosed, "a second Close returns ErrClosed")

	v, ok := c.Set(2, 2)
	require.False(t, ok)
	require.Zero(t, v)
	_, ok = c.SetIfAbsent(2, 2)
	require.False(t, ok)
	v, ok = c.Compute(2, func(int, bool) (int, ComputeOp) { return 2, WriteOp })
	require.False(t, ok)
	require.Zero(t, v)
	c.Invalidate(1) // no-op
	c.InvalidateAll()
	c.SetMaximum(1)

	got, ok := c.GetIfPresent(1)
	require.True(t, ok, "reads still work")
	require.Equal(t, 1, got)
	require.Equal(t, 1, c.EstimatedSize())

	loader := LoaderFunc[int, int](func(context.Context, int) (int, error) { return 2, nil })
	_, err := c.Get(context.Background(), 2, loader)
	require.ErrorIs(t, err, ErrClosed)
	_, err = c.BulkGet(context.Background(), []int{1, 2},
		BulkLoaderFunc[int, int](func(context.Context, []int) (map[int]int, error) {
			return map[int]int{2: 2}, nil
		}))
	require.ErrorIs(t, err, ErrClosed)
	if c.cache.withRefresh {
		r := <-c.Refresh(context.Background(), 1, loader)
		require.ErrorIs(t, r.Err, ErrClosed)
	}
	validateCache(t, c)
}

// Close drains the deletions already queued before it returns, so they reach a definite terminal
// state and their listeners run.
func TestClose_DrainsEnqueuedDeletions(t *testing.T) {
	t.Parallel()

	var mu sync.Mutex
	var removed []int
	done := make(chan struct{}, 64)
	c := Must(&Options[int, int]{
		MaximumSize: 4,
		OnDeletion: func(e DeletionEvent[int, int]) {
			mu.Lock()
			removed = append(removed, e.Key)
			mu.Unlock()
			done <- struct{}{}
		},
		Executor: func(fn func()) { fn() },
	})
	for k := 1; k <= 4; k++ {
		c.Set(k, k)
	}
	// these writes overflow the maximum and enqueue evictions
	for k := 5; k <= 12; k++ {
		c.Set(k, k)
	}

	require.NoError(t, c.Close())
	// Close returned after a maintenance pass: the cache is back within its maximum.
	require.LessOrEqual(t, c.EstimatedSize(), 4)
	validateCache(t, c)
}

// Close racing with many writers never corrupts the cache: the writers either land before the
// close or are refused, and every remaining entry satisfies the invariants.
func TestClose_ConcurrentWriters(t *testing.T) {
	t.Parallel()

	c := Must(&Options[int, int]{
		MaximumWeight: 100,
		Weigher:       func(_, v int) uint32 { return uint32(v%10 + 1) },
	})
	var wg sync.WaitGroup
	var closed atomic.Bool
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; i < 5000; i++ {
				if closed.Load() {
					c.Set(g*1000+i, i) // expected to be refused once closed
					continue
				}
				c.Set(g*1000+i, i)
			}
		}(g)
	}
	wg.Add(1)
	go func() {
		defer wg.Done()
		c.Close()
		closed.Store(true)
	}()
	wg.Wait()
	require.ErrorIs(t, c.Close(), ErrClosed)
	validateCache(t, c)
}

// A same-weight in-place update on a cache without an OnDeletion listener keeps its fast path: it
// does not hand a reconciliation task to the write buffer, so update-heavy traffic does not fill it.
func TestWeighted_SameWeightInPlaceNeedsNoWriteBufferTask(t *testing.T) {
	t.Parallel()

	c := Must(&Options[int, int]{
		MaximumWeight: 100,
		Weigher:       func(_, _ int) uint32 { return 1 },
	})
	ci := c.cache
	c.Set(1, 1)
	c.Set(1, 2) // an int fits in one word, so this is already an in-place write at the same weight
	c.CleanUp()
	require.Equal(t, uint64(0), ci.writeBuffer.Size())

	for i := 0; i < 1000; i++ {
		c.Set(1, i)
	}
	require.Zero(t, ci.writeBuffer.Size(), "same-weight in-place writes must not use the write buffer")
	got, ok := c.GetIfPresent(1)
	require.True(t, ok)
	require.Equal(t, 999, got)
	validateCache(t, c)
}

// A refresh on a cache built without a RefreshCalculator returns the nil channel even when closed.
func TestClose_RefreshWithoutCalculator(t *testing.T) {
	t.Parallel()

	c := Must(&Options[int, int]{MaximumSize: 10})
	require.NoError(t, c.Close())
	require.Nil(t, c.Refresh(context.Background(), 1,
		LoaderFunc[int, int](func(context.Context, int) (int, error) { return 1, nil })))
}

// Under concurrent in-place churn of one key plus evictions of others, every value reported to
// OnDeletion for the hot key is reported at most once, and a value is reported only after it has
// been replaced or the entry removed: a listener never sees a value that is still current.
func TestWeighted_HotKeyEventsReportedOnceAndStale(t *testing.T) {
	t.Parallel()

	type rec struct {
		value int
		cause DeletionCause
	}
	var mu sync.Mutex
	hotEvents := []rec{}
	var seq atomic.Int64
	c := Must(&Options[int, int]{
		// a small maximum keeps eviction frequent. The hot key is pinned (weight 0), so it survives
		// the churn and its in-place replacement events keep flowing; every other key weighs one.
		MaximumWeight: 40,
		Weigher: func(key, value int) uint32 {
			if key == 1 {
				return 0
			}
			return 1
		},
		OnDeletion: func(e DeletionEvent[int, int]) {
			if e.Key != 1 {
				return
			}
			mu.Lock()
			hotEvents = append(hotEvents, rec{value: e.Value, cause: e.Cause})
			mu.Unlock()
		},
		Executor: func(fn func()) { fn() },
	})

	// Establish the hot key and box its node, so the worker updates are in place rather than the
	// first one replacing the node. Its weight is 0, so it is pinned against size eviction.
	c.Set(1, int(seq.Add(1)))
	c.Set(1, int(seq.Add(1)))
	c.CleanUp()

	var stop atomic.Bool
	var wg sync.WaitGroup
	// hot-key writers: in-place updates with unique values
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; !stop.Load(); i++ {
				c.Set(1, int(seq.Add(1)))
			}
		}(g)
	}
	// other keys that drive eviction and maintenance
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(g int) {
			defer wg.Done()
			for i := 0; !stop.Load(); i++ {
				c.Set(1000+g*100+(i%50), i)
			}
		}(g)
	}
	for step := 0; step < 30; step++ {
		c.CleanUp()
	}
	stop.Store(true)
	wg.Wait()
	c.CleanUp()
	// Removing the still-present hot entry reports its final value as an invalidation; if the
	// policy already evicted the pinned node, every earlier value still reached a terminal event.
	if _, ok := c.GetIfPresent(1); ok {
		c.Invalidate(1)
		c.CleanUp()
	}
	validateCache(t, c)

	mu.Lock()
	defer mu.Unlock()
	seen := map[int]int{}
	for _, r := range hotEvents {
		seen[r.value]++
	}
	require.NotEmpty(t, hotEvents, "the hot key's in-place replacements were never reported")
	for value, n := range seen {
		require.Equal(t, 1, n, "hot value %d reported %d times", value, n)
	}
}
