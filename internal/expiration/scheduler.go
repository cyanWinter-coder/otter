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
	"iter"
	"sync"
	"unsafe"

	"github.com/maypok86/otter/v2/internal/generated/node"
)

// generation identifies one deadline update of a node.
//
// Every reschedule of a node begins a new generation and records its number on the node's
// scheduling state. A timer event fires later, when a wheel bucket is swept; it acts only if its
// generation is still the node's current one. An update that moved the deadline, a cancellation
// and a close each invalidate the generations before them, so a stale event can neither remove a
// node's new value nor touch the statistics.
type generation uint64

// nodeState is the scheduling state of one node behind a pointer. The wheel itself stores only
// the node's bucket links; the generation that decides whether an event is still valid lives here.
// A state exists exactly while the node has a current generation, i.e. while it is scheduled.
type nodeState struct {
	// gen is the generation of the deadline update whose event is currently linked. It is never
	// zero for a state that exists: a node's first schedule takes generation 1.
	gen generation
}

// Scheduler arms and fires expiration tasks over a hierarchical timer [Wheel], giving every
// deadline update an independent [generation].
//
// Concurrency: a cache drives scheduling and sweeping from the maintenance path under its
// eviction lock. Close runs from StopAllGoroutines, which must not take that lock (it can be
// called while an iteration holds it), so the Scheduler carries its own mutex. It guards the
// generation table, the closed flag and every wheel mutation, which keeps a Close racing the last
// sweep or a write safe without inverting either lock. The user expiration callback is invoked
// while the mutex is held; the cache's callback only takes a hash bucket lock and never calls
// back into the Scheduler, so it cannot deadlock on it.
//
// Bounding: the wheel links a node into at most one bucket, and the generation table holds one
// state per scheduled node. Repeated deadline updates of one key move its single node and bump
// its generation instead of accumulating tasks, so both the table and the wheel are bounded by
// the number of live entries, not by the update rate.
type Scheduler struct {
	mu    sync.Mutex
	wheel *Wheel
	// states maps a node pointer to the state of its current generation. A node that was never
	// scheduled, or whose generation was revoked by a cancellation, an expiration or a close, has
	// none. A bucket sentinel never gets one. Guarded by mu.
	states map[unsafe.Pointer]*nodeState
	// closed reports that Close ran. Afterwards the scheduler fires no callback and Schedule only
	// unlinks nodes, so a write racing a close converges with the close on the same terminal state.
	// Guarded by mu.
	closed bool
}

// NewScheduler returns a Scheduler whose wheel follows the expiration links that kind describes.
func NewScheduler(kind *node.Kind) *Scheduler {
	s := &Scheduler{
		wheel:  NewWheel(kind),
		states: make(map[unsafe.Pointer]*nodeState),
	}
	// A sweep that keeps a node (the cache declined an entry whose deadline moved later) or that
	// a panic interrupted re-arms the node through this hook. It keeps the generation that armed
	// the event instead of minting a new one: neither a declined expiration nor a retried sweep is
	// a new deadline update, and the update must still expire at most once. The hook runs while an
	// Advance holds mu.
	s.wheel.relink = s.relink
	return s
}

// relink re-arms a node under its current generation. The caller holds mu. A node whose
// generation is gone was cancelled or closed while the bucket was detached, and it stays out of
// the wheel.
func (s *Scheduler) relink(n node.Node, p unsafe.Pointer) {
	if s.closed {
		return
	}
	if _, ok := s.states[p]; !ok {
		return
	}
	s.wheel.schedule(n, p)
}

// Schedule starts a new generation for n and links it into the bucket of its current expiration
// time, revoking whatever event an earlier deadline update of the same node armed. A node that is
// not alive was replaced or removed, so it is unscheduled instead. Replaying an update (a task
// drained twice, or an access reordered before its write) is harmless: each replay takes a fresh
// generation, and the node stays linked exactly once.
func (s *Scheduler) Schedule(n node.Node) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.scheduleLocked(n)
}

// scheduleLocked is Schedule with mu held. It is also the path an expiration callback takes when
// a deadline update arms a new generation while a sweep is processing the old one, so it must not
// take the mutex again.
func (s *Scheduler) scheduleLocked(n node.Node) {
	p := node.PointerOf(n)

	if s.closed {
		// No generation may outlive a close. Unlink rather than arm an event that could fire later.
		s.wheel.unschedule(p)
		delete(s.states, p)
		return
	}

	if !n.IsAlive() {
		s.unscheduleStateLocked(p)
		return
	}

	st := s.states[p]
	if st == nil {
		st = &nodeState{}
		s.states[p] = st
	}
	// A new deadline update supersedes the event the old generation armed, whether it has fired
	// yet or not. The number only moves forward, so a stale event can never match again.
	st.gen++

	// schedule detaches the node from its former bucket before linking it, so this generation has
	// exactly one pending event.
	s.wheel.schedule(n, p)
}

// Unschedule revokes every generation of n and unlinks it. A timer event already queued for the
// node later finds no current generation and does nothing. Cancelling a node that is not
// scheduled is a no-op.
func (s *Scheduler) Unschedule(n node.Node) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.UnscheduleLocked(n)
}

// UnscheduleLocked is Unschedule for a caller that already holds the Scheduler's mutex, in
// particular the expiration callback that Advance invokes while sweeping. Calling it without the
// mutex is a data race.
func (s *Scheduler) UnscheduleLocked(n node.Node) {
	s.unscheduleStateLocked(node.PointerOf(n))
}

// unscheduleStateLocked is the pointer form, with mu held.
func (s *Scheduler) unscheduleStateLocked(p unsafe.Pointer) {
	// Drop the state first: an event detached late can no longer find a current generation.
	delete(s.states, p)
	s.wheel.unschedule(p)
}

// Close closes the scheduler. Afterwards:
//   - no expiration callback runs, including for an event whose deadline has already arrived but
//     whose bucket has not been swept yet;
//   - Schedule and Unschedule only unlink nodes and never create a current generation;
//   - every linked node is unlinked and its state removed, so an event swept while Close is in
//     flight and one swept afterwards reach the same terminal state.
//
// It takes only the Scheduler's own mutex, never the cache's eviction lock, so it is safe to call
// while an iteration holds that lock. It is safe to call Close more than once.
func (s *Scheduler) Close() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	s.closed = true
	for p := range s.states {
		s.wheel.unschedule(p)
	}
	clear(s.states)
}

// Advance moves the wheel's time to nowNanos and fires expire once for each node whose current
// generation has reached its expiration time. expire reports, as the wheel's own callback does,
// whether it removed the node; a node it keeps is re-linked under the same generation for its new
// deadline, so one deadline update still produces exactly one expiration, at one time.
//
// Events whose generation was revoked before the sweep (a newer update, a cancellation or a
// close), and every event of a closed scheduler, are ignored without calling expire.
//
// expire runs while the Scheduler's mutex is held. It must not call back into a locking method
// (Schedule, Unschedule, Advance or Close): a deadline update that has to run inside the callback
// uses the lock-held scheduleLocked path, which a caller outside the package reaches through the
// cache's normal maintenance flow rather than directly.
func (s *Scheduler) Advance(nowNanos int64, expire func(n node.Node, nowNanos int64) bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return
	}
	s.wheel.Advance(nowNanos, func(n node.Node, nowNanos int64) bool {
		return s.fireLocked(n, nowNanos, expire)
	})
}

// fireLocked applies the generation check around the wheel's expire callback and reports whether
// the node must leave the wheel, matching the wheel callback's contract. The caller holds mu.
func (s *Scheduler) fireLocked(n node.Node, nowNanos int64, expire func(n node.Node, nowNanos int64) bool) bool {
	p := node.PointerOf(n)
	st, ok := s.states[p]
	if !ok {
		// The generation was revoked by a newer update, a cancellation or a close. The event is
		// stale by definition: detach it and tell the wheel not to relink it, so it can never
		// reach a callback or accumulate in a later bucket.
		s.wheel.unschedule(p)
		return true
	}
	// Capture the generation for the whole callback. An update that runs while expire takes the
	// hash bucket lock bumps it, so the decision taken below is attributed to the old generation.
	gen := st.gen

	removed := expire(n, nowNanos)

	cur := s.states[p]
	if cur == nil {
		// The state was dropped while expire ran, by a cancellation or a close: the old node
		// leaves the wheel and nothing relinks it.
		return true
	}
	if cur.gen != gen {
		// A newer deadline update owns the node now and has linked its own event. Keep that link
		// and never relink the old generation's node over it.
		return false
	}

	if !removed {
		// Kept: its deadline moved later while the callback ran (the cache rechecks liveness under
		// its bucket lock and declines an entry that is live again). Re-arm the same generation,
		// so this update expires exactly once, at the new deadline.
		s.relink(n, p)
		return false
	}

	// The single expiration of this generation happened; its state is spent.
	delete(s.states, p)
	return true
}

// All returns an iterator over the nodes with a current generation, in no particular order. The
// nodes are snapshotted under the lock, so iterating stays safe while another goroutine sweeps or
// closes the scheduler.
func (s *Scheduler) All() iter.Seq[node.Node] {
	s.mu.Lock()
	var nodes []node.Node
	for n := range s.wheel.All() {
		nodes = append(nodes, n)
	}
	s.mu.Unlock()
	return func(yield func(node.Node) bool) {
		for _, n := range nodes {
			if !yield(n) {
				return
			}
		}
	}
}

// Scheduled reports whether n has a current generation, i.e. whether an event of it is linked.
// It is intended for tests and the cache's invariant checks.
func (s *Scheduler) Scheduled(n node.Node) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	_, ok := s.states[node.PointerOf(n)]
	return ok
}

// generationOf reports the current generation of n and whether one exists. It is intended for
// tests and the cache's invariant checks.
func (s *Scheduler) generationOf(n node.Node) (generation, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if st, ok := s.states[node.PointerOf(n)]; ok {
		return st.gen, true
	}
	return 0, false
}
