// Copyright (c) 2024 Alexey Mayshev and contributors. All rights reserved.
// Copyright 2009 The Go Authors. All rights reserved.
//
// Copyright notice. Initial version of the following code was based on
// the following file from the Go Programming Language core repo:
// https://cs.opensource.google/go/go/+/refs/tags/go1.21.5:src/container/list/list_test.go
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.
// That can be found at https://cs.opensource.google/go/go/+/refs/tags/go1.21.5:LICENSE

package otter

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"unsafe"

	"github.com/maypok86/otter/v2/internal/generated/node"
	"github.com/maypok86/otter/v2/internal/hashmap"
	"github.com/maypok86/otter/v2/internal/xruntime"
)

// call is a load or refresh of one key that its waiters share. Its fields are written only
// in this file: by its registration, by the load, and by group.finish.
type call[K comparable, V any] struct {
	key   K
	value V
	err   error
	// base is the node a refresh was requested for (nil for a load or an absent key). The
	// call's result is written only if base is still the key's node.
	base node.Node
	// done is closed when the call has finished and its result may be read.
	done       chan struct{}
	isRefresh  bool
	isNotFound bool
	isFake     bool
	// ownerCtxDone reports that the load's shared group had no waiter left by the time it
	// returned, so its failure most likely comes from the group's cancellation rather than the
	// key (see failedForOwner).
	ownerCtxDone bool
	// committed reports that the cache has decided what the call writes. It is written under
	// the key's bucket lock in the cache's hash table, before the value is published, and read
	// under it, except by a refresh that joins without the lock (cache.startRefresh): a refresh
	// requested after the value is visible does not join the call that wrote it.
	committed atomic.Bool
	// refused reports that the cache has not written the value a refresh or a load returned:
	// the call was cancelled, or a refresh's node was replaced or expired; or that a refresh of
	// a live value failed or was abandoned (group.abandon), so the key keeps that value. It is
	// written before done is closed: under the key's bucket lock by commitCall, and by abandon,
	// which no commit can follow.
	refused bool
	// group is the shared lifecycle of a load's waiters, detached from every waiter's own
	// context. It is nil for a refresh, a fake call and a call the tests run directly.
	group *loadGroup
	// expiresAt is when the value that the call hands to its waiters from the cache, the one it
	// wrote or the live one it found, expires, and node is the node that held the value then;
	// node is nil if the call hands none, and expiresAt is 0 if entries do not expire. A waiter
	// whose Get started after the value expired does not take it (expiredBefore). Both are written
	// before done is closed.
	expiresAt int64
	node      node.Node
	// invalidations is group.invalidations when the bulk load that returned a fake call started.
	invalidations uint64
}

// loadGroup is the lifecycle a load shares with its waiters. The load runs with the group's
// context, which carries the owner's values but none of its cancellation or deadline. A waiter
// cancels only its own wait, and the group is orphaned once its last waiter leaves, which
// cancels the load's context. The load's own reference is separate: it keeps the group and its
// result alive until the loader returns, whatever the waiters do, so an orphaned load still runs
// to its end and is refused rather than torn down mid-flight.
//
// A bulk load does not replace the groups startLoad made for its calls: it links them to one
// bulk coordinator, set once before the loader runs and never changed, so concurrent BulkGets can
// join a call's group without a data race on the call itself.
type loadGroup struct {
	ctx    context.Context
	cancel context.CancelFunc

	mu sync.Mutex
	// waiters is one for each Get or BulkGet still waiting for the load, including the Get that
	// runs it. It reaches zero only when every waiter has left. A group with no waiters is
	// orphaned: its result writes nothing, and a Get that joined it loads the key again.
	waiters  int
	orphaned bool
	// done is closed once the load has released its own reference, so a waiter's context watcher
	// does not outlive the group it would leave.
	done chan struct{}
	// bulk links the calls of one bulk load. It is set once, before the loader runs, and read
	// afterwards, so it needs no synchronization beyond that happens-before.
	bulk *bulkCoord
}

// bulkCoord coordinates the calls of one bulk load. The bulk loader runs with one context, shared
// through the linked groups, and ends when the last waiter of every linked group has left, or
// when the bulk load finishes. finished is latched by finish so the orphan decision is stable at
// commit time.
type bulkCoord struct {
	ctx    context.Context
	cancel context.CancelFunc

	mu       sync.Mutex
	groups   []*loadGroup
	finished bool
}

// newLoadGroup returns a group whose context keeps the values of ownerCtx but not its
// cancellation or deadline, as a refresh does (context.WithoutCancel). It starts with one
// waiter, the Get that runs the load.
func newLoadGroup(ownerCtx context.Context) *loadGroup {
	ctx, cancel := context.WithCancel(context.WithoutCancel(ownerCtx))
	return &loadGroup{ctx: ctx, cancel: cancel, waiters: 1, done: make(chan struct{})}
}

// linkBulk joins the groups of a bulk load's calls to one coordinator and gives them its context.
// It runs once, in the BulkGet that registered the calls, before any waiter joins them and before
// the bulk loader runs, so neither field changes afterwards.
func linkBulk(groups []*loadGroup, ownerCtx context.Context) *bulkCoord {
	ctx, cancel := context.WithCancel(context.WithoutCancel(ownerCtx))
	b := &bulkCoord{ctx: ctx, cancel: cancel, groups: groups}
	for _, g := range groups {
		g.bulk = b
		g.ctx = ctx
		g.cancel = cancel
	}
	return b
}

// loadCtx is the context the load runs with: the bulk coordinator's for a linked group, the
// group's own otherwise.
func (g *loadGroup) loadCtx() context.Context {
	if g.bulk != nil {
		return g.bulk.ctx
	}
	return g.ctx
}

// join registers a waiter. A caller whose own context has already ended does not join: it must
// not keep a group whose other waiters have left alive.
func (g *loadGroup) join() {
	g.mu.Lock()
	g.waiters++
	g.mu.Unlock()
}

// leave deregisters a waiter. The last one orphans the group and cancels its context, which stops
// a loader that respects it: nobody waits for the load any more.
func (g *loadGroup) leave() {
	g.mu.Lock()
	g.waiters--
	if g.waiters == 0 {
		g.orphaned = true
		g.cancel()
	}
	g.mu.Unlock()
}

// watch leaves the group when waiterCtx ends or the load finishes, whichever comes first. It runs
// on its own goroutine because the Get that owns the load runs the loader itself and cannot leave
// while blocked inside it. stop closes once the load has released its reference, so a watcher of
// a load that has finished does not touch a group another caller may have left already.
func (g *loadGroup) watch(waiterCtx context.Context, stop <-chan struct{}) {
	if waiterCtx.Done() == nil {
		// A context that is never cancelled needs no watcher; the load's finish ends the group.
		return
	}
	go func() {
		select {
		case <-waiterCtx.Done():
			g.leave()
		case <-stop:
		}
	}()
}

// isOrphaned reports whether the bulk load has lost every waiter across its linked groups.
func (b *bulkCoord) isOrphaned() bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.finished {
		return b.orphanedLocked()
	}
	return b.orphanedLocked()
}

// orphanedLocked reports whether every linked group has no waiter left; the caller holds b.mu or
// runs before the coordinator is shared.
func (b *bulkCoord) orphanedLocked() bool {
	for _, g := range b.groups {
		g.mu.Lock()
		empty := g.waiters == 0
		g.mu.Unlock()
		if !empty {
			return false
		}
	}
	return true
}

// finish releases the bulk load's own reference: it ends every watcher and cancels the shared
// context, latching whether every linked group had lost its waiters by then.
func (b *bulkCoord) finish() bool {
	b.mu.Lock()
	b.finished = true
	orphaned := b.orphanedLocked()
	b.mu.Unlock()
	for _, g := range b.groups {
		close(g.done)
	}
	b.cancel()
	return orphaned
}

// finish releases the load's own reference: it closes done, ending every watcher, and cancels a
// context whose last waiter has not, so a loader that ignores orphaning still stops once the load
// is over. It reports whether the group was orphaned, i.e. had no waiter left, by the time the
// load finished: either a waiter left earlier, or the last one leaves in the race with this call,
// since the waiters counter is read under the same lock the waiters use.
func (g *loadGroup) finish() bool {
	g.mu.Lock()
	if g.waiters == 0 {
		g.orphaned = true
	}
	orphaned := g.orphaned
	g.mu.Unlock()
	close(g.done)
	g.cancel()
	return orphaned
}

// isOrphaned reports that the load has no waiter left. A linked group consults its bulk
// coordinator, which is orphaned only once every call of the bulk has lost its waiters. finish
// latches the result the commit reads, so it is stable once the load has finished; the counter
// check covers a call whose finish has not run.
func (g *loadGroup) isOrphaned() bool {
	if g.bulk != nil {
		return g.bulk.isOrphaned()
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.orphaned || g.waiters == 0
}

func newCall[K comparable, V any](key K, isRefresh bool, base node.Node) *call[K, V] {
	c := &call[K, V]{
		key:       key,
		isRefresh: isRefresh,
		base:      base,
		done:      make(chan struct{}),
	}
	return c
}

// newLoadCall is newCall for a load that runs with g, which owns the call's lifecycle.
func newLoadCall[K comparable, V any](key K, g *loadGroup) *call[K, V] {
	c := newCall[K, V](key, false, nil)
	c.group = g
	return c
}

func (c *call[K, V]) Value() V {
	return c.value
}

func (c *call[K, V]) AsPointer() unsafe.Pointer {
	//nolint:gosec // it's ok
	return unsafe.Pointer(c)
}

func (c *call[K, V]) cancel() {
	if c.isFake {
		return
	}
	close(c.done)
}

func (c *call[K, V]) wait() {
	<-c.done
}

// waitContext waits for c to finish or for ctx to end, and returns ctx's error in the latter
// case. A call that has finished by then wins, so its result is not lost to a context that
// ended at the same moment.
func (c *call[K, V]) waitContext(ctx context.Context) error {
	select {
	case <-c.done:
		return nil
	case <-ctx.Done():
		select {
		case <-c.done:
			return nil
		default:
			return ctx.Err()
		}
	}
}

// failedForOwner reports whether c, which has finished, failed after its load's last waiter had
// left. The group's context is then cancelled, so an error most likely comes from that
// cancellation, which says nothing about the key: a waiter with a live context that joined in
// the meantime loads the key again rather than return it. Not every loader wraps
// context.Canceled into its error (an RPC client may return its own status), so any failure
// counts, except the ones that come from the key itself: not found, a panic and
// runtime.Goexit.
func (c *call[K, V]) failedForOwner() bool {
	if !c.ownerCtxDone || c.err == nil || c.isNotFound || errors.Is(c.err, errLoaderExited) {
		return false
	}
	var pe *panicError
	return !errors.As(c.err, &pe)
}

// expiredBefore reports whether c, which has finished, hands its waiters a value from the cache
// that had expired by nowNano; entries must expire. The value stays in the call until the call is
// deleted, and SetExpiresAfter or ExpireAfterRead may move its deadline earlier meanwhile, so the
// node's current deadline counts as well as the recorded one. The node may hold a later value by
// then, whose deadline can only make a waiter miss and load the key again.
func (c *call[K, V]) expiredBefore(nowNano int64) bool {
	return c.node != nil && (c.expiresAt <= nowNano || c.node.ExpiresAt() <= nowNano)
}

// refreshResult is what a manual refresh reports for c once it has finished.
func (c *call[K, V]) refreshResult() RefreshResult[K, V] {
	return RefreshResult[K, V]{
		Key:   c.key,
		Value: c.value,
		Err:   c.err,
	}
}

type mapCallManager[K comparable, V any] struct{}

func (m *mapCallManager[K, V]) FromPointer(ptr unsafe.Pointer) *call[K, V] {
	return (*call[K, V])(ptr)
}

func (m *mapCallManager[K, V]) KeyOffset() uintptr {
	return unsafe.Offsetof(call[K, V]{}.key)
}

// group runs loads and refreshes so that each key has at most one registered at a time (a
// superseded refresh keeps running for the callers that joined it), and owns their lifecycle: a call is registered before it runs, runs with its panics and runtime.Goexit
// caught, and is finished exactly once, whatever fails: its result is committed, then the call
// is deleted and its waiters woken, then the commit is published.
type group[K comparable, V any] struct {
	calls         *hashmap.Map[K, *call[K, V]]
	initMutex     sync.Mutex
	isInitialized atomic.Bool

	// commit decides and applies under the key's bucket lock what a finished call writes. It
	// asks authoritative whether the call's result may be written.
	commit func(cl *call[K, V]) mutation[K, V]
	// publish hands a committed mutation to the policies and listeners.
	publish func(m mutation[K, V])
	// executor runs refresh tasks.
	executor func(fn func())
	// nodeOf returns the key's node in the cache's hash table, or nil.
	nodeOf func(key K) node.Node

	// The counters below change on bulk loads and invalidations, while the fields above are read
	// on every Get and write: they are kept off their cache line.
	_ [xruntime.CacheLineSize]byte
	// bulkLoads is the number of bulk loads in flight, and invalidations counts the invalidations
	// made while there was one, so that a fake call is not written over an invalidation that
	// followed the start of its load (see authoritative).
	bulkLoads     atomic.Int64
	invalidations atomic.Uint64
}

func (g *group[K, V]) init() {
	if !g.isInitialized.Load() {
		g.initMutex.Lock()
		if !g.isInitialized.Load() {
			g.calls = hashmap.New[K, *call[K, V]](&mapCallManager[K, V]{})
			g.isInitialized.Store(true)
		}
		g.initMutex.Unlock()
	}
}

func (g *group[K, V]) getCall(key K) *call[K, V] {
	return g.calls.Get(key)
}

// startLoad registers a load of key, which a Get missed at nowNano, or returns the call already
// registered for it. shouldLoad reports that the caller registered the call and must run it. A
// new load gets a group, owned by that caller, whose context is detached from the caller's: the
// load is shared with every Get that joins it and outlives any one of them.
func (g *group[K, V]) startLoad(
	key K,
	nowNano int64,
	ownerCtx context.Context,
) (c *call[K, V], shouldLoad bool) {
	return g.startCall(key, false, nil, nowNano, ownerCtx)
}

// startRefresh registers a refresh of key, whose node is base (nil if absent), or returns the call
// already registered for it if that call was started from the same base. It is called under the
// key's bucket lock in the cache's hash table (see cache.startRefresh), on the requesting
// goroutine, before the refresh is handed to the executor, so that a write that follows the
// request cancels it. A call started from another base will not be written over the key's
// current state (see isRefreshBase): a load, whose base is nil, never writes over a live value.
// It is replaced rather than joined, and still completes for its own waiters.
func (g *group[K, V]) startRefresh(key K, base node.Node) (c *call[K, V], shouldLoad bool) {
	return g.startCall(key, true, base, 0, context.Background())
}

func (g *group[K, V]) startCall(
	key K,
	isRefresh bool,
	base node.Node,
	nowNano int64,
	ownerCtx context.Context,
) (c *call[K, V], shouldLoad bool) {
	// A refresh's base is the key's live node, read under its bucket lock, so a call started from
	// the same base is not superseded. A committed call has already written its result, in place
	// over that base, so a refresh that joined it would report that result without reloading it.
	joins := func(c *call[K, V]) bool {
		if isRefresh {
			return c.base == base && !c.committed.Load()
		}
		return !g.superseded(c, nowNano)
	}
	// fast path
	if c := g.getCall(key); c != nil && joins(c) {
		return c, shouldLoad
	}

	return g.calls.Compute(key, func(prevCall *call[K, V]) *call[K, V] {
		// double check
		if prevCall != nil && joins(prevCall) {
			return prevCall
		}
		shouldLoad = true
		if isRefresh {
			return newCall[K, V](key, true, base)
		}
		// The caller owns the load: it is the group's first waiter and runs the load itself.
		return newLoadCall[K, V](key, newLoadGroup(ownerCtx))
	}), shouldLoad
}

// superseded reports whether c is a refresh whose base has been removed, replaced or had expired
// by nowNano, so that its result will not be written (see isRefreshBase). An expired base stays
// expired while c is registered: SetExpiresAfter skips an expired entry, and a write over it
// cancels c. Writes and removals cancel a refresh of their
// node under its bucket lock, so a refresh is superseded only by its own commit, which replaces
// or removes the base before finish deletes the call. The next call for its key replaces it
// rather than join it: a Get would wait for a value it then refuses. The refresh still completes
// for the callers that joined it before. A removed or replaced node never comes back, so a
// refresh that is superseded stays so.
func (g *group[K, V]) superseded(c *call[K, V], nowNano int64) bool {
	return c.isRefresh && c.base != nil &&
		(!c.base.IsAlive() || c.base.HasExpired(nowNano) || g.nodeOf(c.key) != c.base)
}

// adopt finishes c, which the caller registered, with a value that is already in the cache,
// without loading it. The value, held by n, expires at expiresAt (see call.expiresAt). The group
// is finished as doCall would finish it: releasing the load's reference, ending the watcher and
// recording whether the waiters had left.
func (g *group[K, V]) adopt(c *call[K, V], value V, expiresAt int64, n node.Node) {
	c.value = value
	c.expiresAt, c.node = expiresAt, n
	g.deleteCall(c)
	if c.group != nil {
		c.ownerCtxDone = c.group.finish()
	}
	c.cancel()
}

// doCall runs load for c, which the caller registered, and finishes c whatever happens, with a
// panic or runtime.Goexit of load as its error. Everything that can panic runs after the defer
// that finishes c: a panic between the registration and that defer would leave c registered,
// and every later load of its key would wait for it. That includes the loader's method, which
// callers pass in a closure rather than as a method value, since the method value of a nil
// loader panics where it is taken.
//
// A load runs with its group's context, detached from the context of the Get that started it:
// the load is shared with its waiters and ends only when the last one leaves, or here when it
// finishes. A refresh keeps the detached context it was registered with (context.WithoutCancel),
// so that it outlives the read that asked for it.
func (g *group[K, V]) doCall(
	ctx context.Context,
	c *call[K, V],
	load func(ctx context.Context, key K) (V, error),
) (err error) {
	returned := false
	defer func() {
		if r := recover(); r != nil {
			err = newPanicError(r)
		} else if !returned {
			// The loader called runtime.Goexit: there is no value, and the waiters must not
			// take the zero value for one.
			err = errLoaderExited
		}

		c.err = err
		c.isNotFound = errors.Is(err, ErrNotFound)
		if c.group != nil {
			// The load's reference goes, and a group whose waiters had all left carries the
			// cancellation its loader most likely failed with.
			c.ownerCtxDone = c.group.finish()
		} else if ctx != nil {
			// A refresh given a nil context panics in WithoutCancel before it replaces ctx, so it
			// is still nil here.
			c.ownerCtxDone = ctx.Err() != nil
		}
		g.finish(c)
	}()

	// After the defer above, so that a nil context a refresh is given panics into it rather than
	// escaping the task. A load runs with its group's context, detached from the context of the Get
	// that started it; a refresh keeps the detached context it was registered with.
	if c.group != nil {
		ctx = c.group.loadCtx()
	} else if c.isRefresh {
		ctx = context.WithoutCancel(ctx)
	}

	c.value, err = load(ctx, c.key)
	returned = true
	return err
}

// doBulkCall is doCall for the calls of a bulk load, all loads or all refreshes. It also adds a
// fake call for each key the loader returned without being asked for.
//
// The calls of a bulk load keep their own groups, linked to one bulk coordinator by the caller:
// the bulk ends only when every Get and BulkGet waiting for any of its calls has left.
func (g *group[K, V]) doBulkCall(
	ctx context.Context,
	callsInBulk map[K]*call[K, V],
	bulkLoad func(ctx context.Context, keys []K) (map[K]V, error),
) (err error) {
	// Counted before the invalidations are read, and until the calls are finished. An invalidation
	// that does not see this load came before it, so the load reads the data source after the
	// change that the invalidation follows.
	g.bulkLoads.Add(1)
	defer g.bulkLoads.Add(-1)
	invalidations := g.invalidations.Load()

	// The coordinator is shared by the load's groups; take it before a fake call can be added.
	var coordinator *bulkCoord
	for _, cl := range callsInBulk {
		if cl.group != nil && cl.group.bulk != nil {
			coordinator = cl.group.bulk
			break
		}
	}
	// The coordinator is released after the calls are finished below: finishing it first would
	// let a watcher leave a group whose call is not finished yet. Its orphan state, which a waiter
	// reads through failedForOwner only once a call's done is closed, is written before that.
	defer func() {
		if coordinator != nil {
			coordinator.finish()
		}
	}()

	returned := false
	defer func() {
		if r := recover(); r != nil {
			err = newPanicError(r)
		} else if !returned {
			err = errLoaderExited
		}

		if err != nil {
			// A key is not found only if the loader left it out of a result: an ErrNotFound
			// for the whole bulk does not remove the keys.
			for _, cl := range callsInBulk {
				cl.err = err
				cl.isNotFound = false
			}
		}

		// Every call is finished, even if finishing one of them panics or calls runtime.Goexit: an
		// unfinished call would block its waiters and every later load of its key.
		var finishPanic any
		exited := true
		defer func() {
			if exited {
				// runtime.Goexit, which runs only deferred calls, left the loop below. The calls it
				// did not reach are finished as finish finishes the call that exited: uncommitted,
				// with what the loader returned for them, since it did return.
				for _, cl := range callsInBulk {
					select {
					case <-cl.done:
					default:
						g.deleteCall(cl)
						cl.cancel()
					}
				}
			}
		}()
		for _, cl := range callsInBulk {
			func() {
				defer func() {
					if r := recover(); r != nil && finishPanic == nil {
						finishPanic = r
					}
				}()
				// Write the orphan state before finish closes the call's done, so a waiter that
				// wakes on it never reads ownerCtxDone before it is set. The coordinator is
				// finished only afterwards, in the outer defer.
				if coordinator != nil && cl.group != nil && cl.group.bulk == coordinator {
					cl.ownerCtxDone = coordinator.isOrphaned()
				}
				g.finish(cl)
			}()
		}
		exited = false
		if finishPanic != nil {
			panic(finishPanic)
		}
	}()

	keys := make([]K, 0, len(callsInBulk))
	isRefresh := false
	for k, cl := range callsInBulk {
		keys = append(keys, k)
		isRefresh = cl.isRefresh
	}

	if coordinator != nil {
		ctx = coordinator.ctx
	} else if isRefresh {
		ctx = context.WithoutCancel(ctx)
	}
	res, err := bulkLoad(ctx, keys)
	returned = true
	ownerCtxDone := ctx.Err() != nil

	for k, cl := range callsInBulk {
		if coordinator == nil {
			cl.ownerCtxDone = ownerCtxDone
		}
		v, ok := res[k]
		if ok {
			cl.value = v
		} else {
			// A key the loader left out is not found, just as if Loader.Load had returned
			// ErrNotFound: without the error, every reader would take the zero value for a
			// loaded one.
			cl.err = ErrNotFound
			cl.isNotFound = true
		}
	}

	for k, v := range res {
		if _, ok := callsInBulk[k]; ok {
			continue
		}
		callsInBulk[k] = &call[K, V]{
			key:           k,
			value:         v,
			isFake:        true,
			isRefresh:     isRefresh,
			invalidations: invalidations,
		}
	}

	return err
}

// finish commits the result of c, then deletes c, wakes its waiters and publishes the commit.
// Deleting c only after the commit has published the value closes a window in which a new
// load of the key could start before the value is visible. If committing panics (the weigher
// or a calculator) or calls runtime.Goexit, c is still deleted and its waiters are woken, with
// the panic as its error: left registered, it would block every later load of its key.
func (g *group[K, V]) finish(c *call[K, V]) {
	finished := false
	defer func() {
		if finished {
			return
		}
		if !c.isFake {
			g.deleteCall(c)
		}
		if r := recover(); r != nil {
			c.err = newPanicError(r)
			c.cancel()
			panic(r)
		}
		c.cancel()
	}()

	m := g.commit(c)
	if !c.isFake {
		g.deleteCall(c)
	}
	finished = true
	c.cancel()
	g.publish(m)
}

// authoritative reports whether the result of c may be written over prev, the key's entry when
// c finishes. It runs under the key's bucket lock, before c is deleted.
//
// A call is stale once a write or an invalidation has deleted it. It is also stale if its base
// node was replaced, removed or has expired in the meantime, so a load, whose base is nil, never
// writes over a live value. A load whose last waiter has left is orphaned and writes nothing
// either: its result belongs to nobody, and a Get that joined it loads the key again. A key the
// bulk loader returned without being asked for was not registered before the load, so a write
// during the load could not cancel it: it only fills a gap, where the key has no live value and
// no load of its own, and only if no key has been invalidated since the load started, since the
// value may have been read from the data source before the invalidation.
func (g *group[K, V]) authoritative(c *call[K, V], prev previous[K, V], nowNano int64) bool {
	if c.isFake {
		return !prev.live && g.getCall(c.key) == nil && g.invalidations.Load() == c.invalidations
	}
	if g.getCall(c.key) != c || !isRefreshBase(c.base, prev.node, nowNano) {
		return false
	}
	return c.group == nil || !c.group.isOrphaned()
}

// isRefreshBase reports whether current, the key's node when a refresh completes, is still the
// node base that the refresh was requested for. A refresh of an absent key (base == nil) also
// matches an expired node, which the request did not see. A base that has expired since the
// request is absent, so there is nothing left to refresh.
func isRefreshBase(base, current node.Node, nowNano int64) bool {
	if base != nil {
		return current != nil && current == base && !current.HasExpired(nowNano)
	}
	return current == nil || current.HasExpired(nowNano)
}

// submitRefresh submits a refresh task that finishes the calls in owned, which the caller
// registered. If the executor panics or calls runtime.Goexit, the calls are finished here with
// the panic or errRefreshExited as their error: left registered, they would block every later
// load of their keys. The task is then abandoned, so that an executor that scheduled it before
// failing does not finish the calls again.
func (g *group[K, V]) submitRefresh(owned []*call[K, V], task func()) {
	const (
		submitted = iota
		started
		abandoned
	)
	var state atomic.Int32
	returned := false
	defer func() {
		if returned {
			return
		}
		// recover returns nil during runtime.Goexit, which goes on after this function.
		r := recover()
		if state.CompareAndSwap(submitted, abandoned) {
			g.abandon(owned, r)
		}
		if r != nil {
			panic(r)
		}
	}()
	g.executor(func() {
		if !state.CompareAndSwap(submitted, started) {
			return
		}
		task()
	})
	returned = true
}

// abandon finishes the calls in owned, which the caller registered and will not run, with the
// panic r as their error, or errRefreshExited if r is nil (runtime.Goexit). A refresh of a live
// value is refused, as a failed one is (see commitCall): a Get that joined it after missing the
// key takes the value the key keeps. No task runs these calls, so commitCall never does either,
// and waiters read refused only after done is closed.
func (g *group[K, V]) abandon(owned []*call[K, V], r any) {
	var err error = errRefreshExited
	if r != nil {
		err = newPanicError(r)
	}
	for _, cl := range owned {
		cl.err = err
		cl.refused = cl.base != nil
		g.deleteCall(cl)
		cl.cancel()
	}
}

func (g *group[K, V]) deleteCall(c *call[K, V]) (deleted bool) {
	// fast path
	if got := g.getCall(c.key); got != c {
		return false
	}

	cl := g.calls.Compute(c.key, func(prevCall *call[K, V]) *call[K, V] {
		// double check
		if prevCall == c {
			// delete
			return nil
		}
		return prevCall
	})
	return cl == nil
}

// delete removes the call registered for key, if any. Every write and invalidation of a cache
// that has loaded at least once comes here, and there is rarely a call to remove, so the lock-free
// lookup skips taking the bucket lock. A call registered concurrently can be missed by the lookup
// just as by Compute, which sees the bucket at one moment too.
// invalidate deletes the call registered for key, as delete does, for an invalidation of key.
// While a bulk load is in flight, it also counts the invalidation, which keeps the fake calls of
// that load from being written. It is called under the key's bucket lock in the cache's hash
// table, as is authoritative for a fake call of key.
func (g *group[K, V]) invalidate(key K) {
	if g.bulkLoads.Load() > 0 {
		g.invalidations.Add(1)
	}
	g.delete(key)
}

func (g *group[K, V]) delete(key K) {
	if !g.isInitialized.Load() || g.getCall(key) == nil {
		return
	}

	g.calls.Compute(key, func(prevCall *call[K, V]) *call[K, V] {
		return nil
	})
}

// deleteOnRemoval removes the call registered for key when the key's entry is evicted or expires,
// unless it is a load still in flight: a refresh of an existing node, or a call that has already
// committed its value. A committed call stays registered until it finishes, and a Get that
// joined it after the removal would get back the value just removed. An in-flight load is kept:
// it was most likely started because this very entry has expired. So is a refresh of an absent
// key, which loads it in the same way: an expired entry that was still in the table when the
// refresh was requested is not a value of the key.
//
// It is called under the key's bucket lock in the cache's hash table, which guards committed.
// Every eviction comes here, so as in delete a lookup without the lock comes first; isRefresh and
// base are set before the call is registered and never change.
func (g *group[K, V]) deleteOnRemoval(key K) {
	if !g.isInitialized.Load() {
		return
	}
	if cl := g.getCall(key); cl == nil || !droppedOnRemoval(cl) {
		return
	}

	g.calls.Compute(key, func(prevCall *call[K, V]) *call[K, V] {
		if prevCall != nil && droppedOnRemoval(prevCall) {
			return nil
		}
		return prevCall
	})
}

func droppedOnRemoval[K comparable, V any](c *call[K, V]) bool {
	return (c.isRefresh && c.base != nil) || c.committed.Load()
}
