// Copyright (c) 2026 Alexey Mayshev and contributors. All rights reserved.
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
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/maypok86/otter/v2/stats"
)

// Each deadline update of a key owns an independent generation. An entry whose deadline a read
// moved from write-TTL to access-TTL must survive its former, earlier deadline; the stale event
// of the old generation cannot remove the new value.
func TestCache_AccessTTLRevokesWriteTTLDeadline(t *testing.T) {
	t.Parallel()

	clk := newNonTickingClock()
	c := Must(&Options[int, int]{
		Clock:            clk,
		ExpiryCalculator: ExpiryAccessing[int, int](10 * time.Second),
		Executor:         func(fn func()) { fn() },
	})

	c.Set(1, 1) // write-TTL deadline at t=10
	clk.Sleep(5 * time.Second)
	c.GetIfPresent(1) // access moves the deadline to t=15

	clk.Sleep(6 * time.Second) // now t=11: the write deadline passed, the access one did not
	c.CleanUp()

	// GetEntryQuietly has no access side effect: a plain Get would itself extend the access-TTL
	// deadline and mask the very behavior under test.
	_, ok := c.GetEntryQuietly(1)
	require.True(t, ok, "the stale write-TTL event removed the value before its access-TTL deadline")

	clk.Sleep(6 * time.Second) // now t=17: the access deadline (t=15) has passed too
	c.CleanUp()
	_, ok = c.GetEntryQuietly(1)
	require.False(t, ok, "the entry must expire at its current, access-TTL deadline")
}

// Repeated deadline updates of one key schedule it once, whatever their number: the scheduler may
// not accumulate an unbounded number of tasks per key.
func TestCache_RepeatedDeadlineUpdatesScheduleOnce(t *testing.T) {
	t.Parallel()

	clk := newNonTickingClock()
	c := Must(&Options[int, int]{
		MaximumSize:      10,
		Clock:            clk,
		ExpiryCalculator: ExpiryAccessing[int, int](time.Minute),
		Executor:         func(fn func()) { fn() },
	})
	c.Set(1, 1)
	ci := c.cache

	for range 1000 {
		clk.Sleep(time.Second)
		c.GetIfPresent(1)
		c.CleanUp()
	}

	linked := 0
	for n := range ci.timerWheel.All() {
		if ci.nodeManager.Key(n) == 1 {
			linked++
		}
	}
	require.Equal(t, 1, linked, "the key is scheduled %d times, want exactly one event", linked)
	require.True(t, ci.timerWheel.Scheduled(ci.hashmap.Get(1)))
	validateCache(t, c)
}

// After the scheduler is closed with StopAllGoroutines, an expiration whose deadline has passed
// neither removes an entry nor records an eviction: the close and an expiration converge on the
// same terminal state, and no callback runs twice or after close.
func TestCache_CloseStopsExpirationAndStats(t *testing.T) {
	t.Parallel()

	clock := &manualTickClock{nonTickingClock: newNonTickingClock(), ticks: make(chan time.Time)}
	counter := stats.NewCounter()
	var deletions atomic.Int64
	c := Must(&Options[int, int]{
		Clock:            clock,
		ExpiryCalculator: ExpiryWriting[int, int](time.Minute),
		StatsRecorder:    counter,
		Executor:         func(fn func()) { fn() },
		OnDeletion: func(e DeletionEvent[int, int]) {
			if e.Cause == CauseExpiration {
				deletions.Add(1)
			}
		},
	})
	c.Set(1, 1)
	require.True(t, c.StopAllGoroutines())
	// Idempotent: a second call changes nothing and reports that nothing was stopped this time.
	require.False(t, c.StopAllGoroutines())

	clock.Sleep(2 * time.Minute)
	c.CleanUp()

	require.Equal(t, uint64(0), counter.Snapshot().Evictions, "a closed scheduler recorded an eviction")
	require.Equal(t, int64(0), deletions.Load(), "a closed scheduler ran an expiration callback")
	require.NotNil(t, c.cache.hashmap.Get(1), "the entry was removed after the scheduler closed")
}

// A deadline reached exactly at the advance time expires once, while the node's current generation
// is live, and never a second time on a later advance.
func TestCache_ExpirationCallbackRunsOnceAtDeadline(t *testing.T) {
	t.Parallel()

	clk := newNonTickingClock()
	var expired atomic.Int64
	c := Must(&Options[int, int]{
		Clock:            clk,
		ExpiryCalculator: ExpiryWriting[int, int](time.Minute),
		Executor:         func(fn func()) { fn() },
		OnDeletion: func(e DeletionEvent[int, int]) {
			if e.Cause == CauseExpiration {
				expired.Add(1)
			}
		},
	})
	c.Set(1, 1)
	deadline := clk.NowNano() + int64(time.Minute)

	clk.Sleep(time.Minute)
	require.Equal(t, clk.NowNano(), deadline)
	c.CleanUp()
	c.CleanUp() // a second pass must not report the same expiration again

	require.Equal(t, int64(1), expired.Load())
	require.Nil(t, c.cache.hashmap.Get(1))
}

// A custom expiry calculator keeps its semantics across a generation change: the deadline the
// calculator returns is the one the new generation is armed with, including a shorter one.
func TestCache_GenerationChangeKeepsCustomCalculatorDeadline(t *testing.T) {
	t.Parallel()

	clk := newNonTickingClock()
	c := Must(&Options[int, int]{
		MaximumSize:      10,
		Clock:            clk,
		ExpiryCalculator: &countingExpiry{}, // value is the TTL in seconds
		Executor:         func(fn func()) { fn() },
	})
	c.Set(1, 100) // deadline t=100

	c.Set(1, 10) // earlier custom deadline t=10 replaces the node and its generation
	newNode := c.cache.hashmap.Get(1)
	require.Equal(t, int64(10), newNode.ExpiresAt()/int64(time.Second))

	clk.Sleep(11 * time.Second)
	c.CleanUp()
	require.Nil(t, c.cache.hashmap.Get(1), "the entry must expire at the custom calculator's 10s deadline")
	validateCache(t, c)
}

// The generation table and the wheel agree: every live entry has exactly one scheduled node, and
// a cancelled entry leaves neither a generation nor a wheel link.
func TestCache_CancelLeavesNoGenerationOrLink(t *testing.T) {
	t.Parallel()

	clk := newNonTickingClock()
	c := Must(&Options[int, int]{
		Clock:            clk,
		ExpiryCalculator: ExpiryWriting[int, int](time.Minute),
		Executor:         func(fn func()) { fn() },
	})
	c.Set(1, 1)
	ci := c.cache
	n := ci.hashmap.Get(1)
	require.True(t, ci.timerWheel.Scheduled(n))

	c.Invalidate(1)
	require.False(t, ci.timerWheel.Scheduled(n), "an invalidated node kept its generation")

	var linked int
	for range ci.timerWheel.All() {
		linked++
	}
	require.Zero(t, linked, "an invalidated node stayed linked in the wheel")
}
