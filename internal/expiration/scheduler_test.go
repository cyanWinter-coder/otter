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

package expiration

import (
	"sync/atomic"
	"testing"
	"time"

	"github.com/maypok86/otter/v2/internal/generated/node"
	"github.com/stretchr/testify/require"
)

func sec(n int64) int64 {
	return (time.Duration(n) * time.Second).Nanoseconds()
}

func newTestManager(t *testing.T) *node.Manager[string, string] {
	t.Helper()
	return node.NewManager[string, string](node.Config{WithExpiration: true})
}

// scheduledInWheel reports the wheel levels whose buckets hold n.
func scheduledInWheel(s *Scheduler, n node.Node) []int {
	var levels []int
	p := node.PointerOf(n)
	for level, bucket := range s.wheel.wheel {
		for _, root := range bucket {
			for f := s.wheel.links(root).Next; f != root; f = s.wheel.links(f).Next {
				if f == p {
					levels = append(levels, level)
				}
			}
		}
	}
	return levels
}

func countScheduled(s *Scheduler) int {
	count := 0
	for range s.All() {
		count++
	}
	return count
}

// armStaleEvent links n into the level-0 bucket that the next Advance to nowNanos sweeps,
// without giving it a generation. It models an event that an earlier deadline update armed and
// that the update, a cancellation or a close left behind, so the sweep must treat it as stale.
// The wheel's time is left at zero: the advance to nowNanos then sweeps the bucket.
func armStaleEvent(s *Scheduler, n node.Node, nowNanos int64) {
	p := node.PointerOf(n)
	root := s.wheel.findBucket(toWheel(nowNanos))
	s.wheel.link(root, p)
}

// A fresh node gets generation 1, and each deadline update its own generation.
func TestScheduler_GenerationPerUpdate(t *testing.T) {
	t.Parallel()

	nm := newTestManager(t)
	s := NewScheduler(nm.Kind)
	now := sec(100)
	n := nm.Create("k", "", now+sec(10), 0, 1)

	s.Schedule(n)
	gen, ok := s.generationOf(n)
	require.True(t, ok)
	require.Equal(t, generation(1), gen)

	n.SetExpiresAt(now + sec(20))
	s.Schedule(n)
	gen, ok = s.generationOf(n)
	require.True(t, ok)
	require.Equal(t, generation(2), gen)

	n.SetExpiresAt(now + sec(5))
	s.Schedule(n)
	gen, _ = s.generationOf(n)
	require.Equal(t, generation(3), gen)
}

// Repeated deadline updates keep one node linked once: no unbounded task accumulation per key.
func TestScheduler_OneEventPerNodeHoweverManyUpdates(t *testing.T) {
	t.Parallel()

	nm := newTestManager(t)
	s := NewScheduler(nm.Kind)
	now := sec(0)
	n := nm.Create("k", "", now+sec(1000), 0, 1)

	for i := 1; i <= 10_000; i++ {
		n.SetExpiresAt(now + sec(int64(1000+i)))
		s.Schedule(n)
		if got := scheduledInWheel(s, n); len(got) != 1 {
			t.Fatalf("after %d updates the node is linked %d times, want exactly 1", i, len(got))
		}
		require.Equal(t, 1, countScheduled(s))
	}
}

// The core race from the issue: an old, earlier deadline must not delete the value after a read
// moved the deadline later. The stale event is ignored and the fresh generation survives.
func TestScheduler_StaleEventCannotRemoveNewValue(t *testing.T) {
	t.Parallel()

	nm := newTestManager(t)
	s := NewScheduler(nm.Kind)
	now := sec(0)
	n := nm.Create("k", "", now+sec(20), 0, 1)
	s.Schedule(n) // current generation, deadline t=20

	// A stale event from an earlier deadline update is still reachable in a bucket that the
	// advance to t=10 sweeps, but it has no current generation. It must be ignored.
	stale := nm.Create("stale", "", now+sec(10), 0, 1)
	armStaleEvent(s, stale, sec(10))

	var fired atomic.Int64
	s.Advance(sec(10), func(node.Node, int64) bool {
		fired.Add(1)
		return true
	})

	// The stale event at the old deadline must not run the callback at all.
	require.Equal(t, int64(0), fired.Load(), "the stale generation fired the expiration callback")
	require.True(t, s.Scheduled(n), "the current generation was lost")
	require.Equal(t, 1, countScheduled(s))
	require.Empty(t, scheduledInWheel(s, stale), "the stale event was not detached")

	// The current generation still fires exactly once at its own deadline.
	var fresh atomic.Int64
	s.Advance(sec(20), func(node.Node, int64) bool {
		fresh.Add(1)
		return true
	})
	require.Equal(t, int64(1), fresh.Load(), "the current generation must fire once")
	require.False(t, s.Scheduled(n))
	require.Equal(t, 0, countScheduled(s))
}

// A deadline moved earlier still fires at the earlier time: the new generation replaces the old.
func TestScheduler_EarlierDeadlineFiresEarly(t *testing.T) {
	t.Parallel()

	nm := newTestManager(t)
	s := NewScheduler(nm.Kind)
	n := nm.Create("k", "", sec(100), 0, 1)
	s.Schedule(n)

	n.SetExpiresAt(sec(20))
	s.Schedule(n)

	var fired atomic.Int64
	s.Advance(sec(20), func(node.Node, int64) bool {
		fired.Add(1)
		return true
	})
	require.Equal(t, int64(1), fired.Load())
	require.False(t, s.Scheduled(n))
}

// Cancellation revokes the current generation: a queued event becomes a no-op, and cancelling
// twice or cancelling an unscheduled node is harmless.
func TestScheduler_CancelIgnoresQueuedEvent(t *testing.T) {
	t.Parallel()

	nm := newTestManager(t)
	s := NewScheduler(nm.Kind)
	n := nm.Create("k", "", sec(10), 0, 1)
	s.Schedule(n)
	other := nm.Create("o", "", sec(10), 0, 1)
	s.Schedule(other)

	s.Unschedule(n)
	require.False(t, s.Scheduled(n))
	s.Unschedule(n) // idempotent

	var fired atomic.Int64
	s.Advance(sec(10), func(node.Node, int64) bool {
		fired.Add(1)
		return true
	})
	require.Equal(t, int64(1), fired.Load(), "only the still-scheduled node may fire")
	require.False(t, s.Scheduled(other))
}

// After a cancel, scheduling the same node afresh starts a generation that does fire.
func TestScheduler_ScheduleAfterCancelIsNewGeneration(t *testing.T) {
	t.Parallel()

	nm := newTestManager(t)
	s := NewScheduler(nm.Kind)
	n := nm.Create("k", "", sec(10), 0, 1)
	s.Schedule(n)
	s.Unschedule(n)

	n.SetExpiresAt(sec(30))
	s.Schedule(n)
	gen, ok := s.generationOf(n)
	require.True(t, ok)
	// A cancel deletes the node's state and unlinks it, so no event of the old generation is
	// reachable. The fresh schedule therefore starts again at generation 1 without any stale
	// event being able to match it.
	require.Equal(t, generation(1), gen)

	var fired atomic.Int64
	s.Advance(sec(30), func(node.Node, int64) bool {
		fired.Add(1)
		return true
	})
	require.Equal(t, int64(1), fired.Load())
}

// Close converges with cancellation and expiration on the same terminal state: no callback runs,
// nothing stays scheduled, and a later Advance or Schedule cannot revive events.
func TestScheduler_CloseStopsAllCallbacks(t *testing.T) {
	t.Parallel()

	nm := newTestManager(t)
	s := NewScheduler(nm.Kind)
	nodes := []node.Node{
		nm.Create("k1", "", sec(10), 0, 1),
		nm.Create("k2", "", sec(20), 0, 1),
	}
	for _, n := range nodes {
		s.Schedule(n)
	}

	s.Close()
	require.Equal(t, 0, countScheduled(s))

	var fired atomic.Int64
	s.Advance(sec(100), func(node.Node, int64) bool {
		fired.Add(1)
		return true
	})
	require.Equal(t, int64(0), fired.Load(), "a closed scheduler must not fire any callback")

	// A write racing the close cannot arm an event.
	live := nm.Create("k3", "", sec(5), 0, 1)
	s.Schedule(live)
	require.False(t, s.Scheduled(live))
	require.Equal(t, 0, countScheduled(s))

	// Close is idempotent.
	s.Close()
}

// Exactly at the deadline the entry expires (boundary semantics: HasExpired uses <=).
func TestScheduler_ExpiresAtTheDeadline(t *testing.T) {
	t.Parallel()

	nm := newTestManager(t)
	s := NewScheduler(nm.Kind)
	deadline := sec(42)
	n := nm.Create("k", "", deadline, 0, 1)
	s.Schedule(n)

	var at int64
	s.Advance(deadline, func(_ node.Node, nowNanos int64) bool {
		at = nowNanos
		return true
	})
	require.Equal(t, deadline, at)
	require.False(t, s.Scheduled(n))
}

// An advance that stays before the deadline keeps the entry; it expires on a later advance that
// reaches another bucket. The two advances are a coarse bucket apart on purpose: the wheel sweeps
// whole ~1s level-0 buckets, and a node that survives a sweep is re-armed into a later bucket.
func TestScheduler_BeforeDeadlineKeepsEntry(t *testing.T) {
	t.Parallel()

	nm := newTestManager(t)
	s := NewScheduler(nm.Kind)
	n := nm.Create("k", "", sec(42), 0, 1)
	s.Schedule(n)

	s.Advance(sec(5), func(node.Node, int64) bool {
		t.Fatal("the entry must not expire before its deadline")
		return true
	})
	require.True(t, s.Scheduled(n))

	var fired atomic.Int64
	s.Advance(sec(43), func(node.Node, int64) bool {
		fired.Add(1)
		return true
	})
	require.Equal(t, int64(1), fired.Load())
}

// When the callback keeps the node because its deadline moved later, the same generation is
// re-armed and the update expires exactly once.
func TestScheduler_KeptNodeExpiresOnceUnderSameGeneration(t *testing.T) {
	t.Parallel()

	nm := newTestManager(t)
	s := NewScheduler(nm.Kind)
	n := nm.Create("k", "", sec(10), 0, 1)
	s.Schedule(n)
	before, _ := s.generationOf(n)

	var calls atomic.Int64
	s.Advance(sec(10), func(cb node.Node, nowNanos int64) bool {
		calls.Add(1)
		// A writer extends the entry after the wheel found it expired.
		cb.SetExpiresAt(nowNanos + sec(30))
		return false // decline the removal
	})

	require.Equal(t, int64(1), calls.Load())
	gen, ok := s.generationOf(n)
	require.True(t, ok)
	require.Equal(t, before, gen, "a declined expiration keeps its generation")

	s.Advance(sec(40), func(node.Node, int64) bool {
		calls.Add(1)
		return true
	})
	require.Equal(t, int64(2), calls.Load(), "the re-armed generation fires once at its new deadline")
	require.False(t, s.Scheduled(n))
}

// A callback that declines the node while a newer generation has taken over must not relink the
// old node over the new event.
func TestScheduler_NewGenerationDuringCallbackWins(t *testing.T) {
	t.Parallel()

	nm := newTestManager(t)
	s := NewScheduler(nm.Kind)
	n := nm.Create("k", "", sec(10), 0, 1)
	s.Schedule(n)

	s.Advance(sec(10), func(cb node.Node, nowNanos int64) bool {
		// While the old generation is being processed, a deadline update starts a new one. The
		// callback runs while the sweep holds the mutex, so it uses the lock-held scheduling path,
		// as a deadline update interleaved with an in-progress expiration does internally.
		cb.SetExpiresAt(nowNanos + sec(50))
		s.scheduleLocked(cb)
		return false // the old callback declines
	})

	gen, ok := s.generationOf(n)
	require.True(t, ok)
	require.Equal(t, generation(2), gen)
	require.Equal(t, 1, len(scheduledInWheel(s, n)), "the new generation owns the single link")

	var fired atomic.Int64
	s.Advance(sec(60), func(node.Node, int64) bool {
		fired.Add(1)
		return true
	})
	require.Equal(t, int64(1), fired.Load())
}

// Scheduling a node that is no longer alive cancels it rather than arming an event.
func TestScheduler_ScheduleDeadNode(t *testing.T) {
	t.Parallel()

	nm := newTestManager(t)
	s := NewScheduler(nm.Kind)
	n := nm.Create("k", "", sec(10), 0, 1)
	s.Schedule(n)
	n.Die()
	s.Schedule(n)

	require.False(t, s.Scheduled(n))
	require.Equal(t, 0, len(scheduledInWheel(s, n)))
	var fired atomic.Int64
	s.Advance(sec(10), func(node.Node, int64) bool {
		fired.Add(1)
		return true
	})
	require.Equal(t, int64(0), fired.Load())
}

// A panic in an expiration callback leaves every not-yet-expired node scheduled under its
// generation, and the interrupted sweep is retried without double-firing the callback.
func TestScheduler_PanicKeepsGenerations(t *testing.T) {
	t.Parallel()

	nm := newTestManager(t)
	s := NewScheduler(nm.Kind)
	now := sec(0)
	nodes := []node.Node{
		nm.Create("k1", "", now+sec(1), 0, 1),
		nm.Create("k2", "", now+sec(1), 0, 1),
		nm.Create("k3", "", now+sec(1), 0, 1),
	}
	for _, n := range nodes {
		s.Schedule(n)
	}
	gens := make(map[node.Node]generation, len(nodes))
	for _, n := range nodes {
		g, _ := s.generationOf(n)
		gens[n] = g
	}

	var expired []node.Node
	func() {
		defer func() {
			require.Equal(t, "boom", recover())
		}()
		s.Advance(sec(2), func(n node.Node, _ int64) bool {
			if nm.Key(n) == "k2" {
				panic("boom")
			}
			expired = append(expired, n)
			return true
		})
	}()

	// The nodes the panic did not let expire (the failing k2 and the not-yet-visited k3) keep
	// their generations and their wheel links; k1 expired once before the panic and is gone.
	for _, n := range nodes[1:] {
		g, ok := s.generationOf(n)
		require.True(t, ok, "node %s lost its generation after the panic", nm.Key(n))
		require.Equal(t, gens[n], g, "node %s changed generation on a retried sweep", nm.Key(n))
		require.NotEmpty(t, scheduledInWheel(s, n), "node %s was not relinked after the panic", nm.Key(n))
	}
	require.False(t, s.Scheduled(nodes[0]), "the node that expired before the panic must stay gone")

	var second []node.Node
	s.Advance(sec(70), func(n node.Node, _ int64) bool {
		second = append(second, n)
		return true
	})
	require.Len(t, second, len(nodes)-len(expired), "the retry expires exactly the nodes the panic left")
}
