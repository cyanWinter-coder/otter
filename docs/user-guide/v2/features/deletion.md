---
tags:
  - v2
---

# Deletion

Terminology:

- **eviction** means deletion due to the policy
- **invalidation** means manual deletion by the caller
- **deletion** occurs as a consequence of invalidation or eviction

## Invalidation

At any time, you may explicitly invalidate cache entries rather than waiting for entries to be evicted.

```go
// individual key
cache.Invalidate(key)
// all keys
cache.InvalidateAll()
```

## Deletion Handlers

```go
cache := otter.Must(&otter.Options[string, string]{
	OnDeletion: func(e otter.DeletionEvent[string, string]) {
		fmt.Printf("Key %s was deleted (%s)\n", e.Key, e.Cause)
    },
    OnAtomicDeletion: func(e otter.DeletionEvent[string, string]) {
        fmt.Printf("Key %s was deleted (%s)\n", e.Key, e.Cause)
    },
})
```

You may specify a deletion handler for your cache to perform some operation when an entry is deleted, via `OnDeletion`. These operations are executed asynchronously using a goroutine by default.

When the operation must be performed synchronously with deletion, use `OnAtomicDeletion` instead.

A value replaced in place is reported to `OnDeletion` when maintenance processes the update, not on the writing goroutine: the event of the replaced value is always ordered with the eviction or expiration that removes the entry, and only the value that actually leaves is the last one reported for a key. A value that is replaced by a node swap is reported when the write is applied, as before.

## Closing the cache

`Close` stops a cache from accepting writes while keeping its entries readable:

```go
err := cache.Close()
```

After `Close`, `Set`, `SetIfAbsent`, the `Compute` family, `Invalidate`, `InvalidateAll`, `SetExpiresAfter`, `SetRefreshableAfter` and `SetMaximum` no longer change the cache, a `Get`/`BulkGet` that would have to load returns `otter.ErrClosed`, and a `Refresh`/`BulkRefresh` reports the same error. Reads (`GetIfPresent`, `GetEntry`, `GetEntryQuietly`, iteration) keep working on the entries that remain.

`Close` first drains the maintenance work that was already queued, so an enqueued eviction or deletion still completes and reaches its `OnDeletion` handler. It does not remove the remaining entries — call `InvalidateAll` first if that is needed — and it does not wait for executor tasks that are already running. Calling `Close` more than once returns `otter.ErrClosed` after the first call.
