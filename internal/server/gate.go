package server

import (
	"context"
	"errors"
	"sync"
	"sync/atomic"
	"time"
)

var (
	errServerBusy   = errors.New("server is busy processing another request")
	errQueueTimeout = errors.New("timed out waiting in request queue")
)

type gateStats struct {
	Active   int
	Waiting  int
	MaxQueue int
	Rejected int64
	TimedOut int64
}

type gateWaiter struct {
	granted chan struct{}
	done    bool // guarded by admissionGate.mu
}

// admissionGate enforces single-request execution (concurrency = 1) with an optional
// bounded FIFO queue (maxQueue == 0 rejects immediately), context cancellation, and wait timeout.
type admissionGate struct {
	mu           sync.Mutex
	active       bool
	maxQueue     int
	queueTimeout time.Duration
	waiters      []*gateWaiter

	rejected atomic.Int64
	timedOut atomic.Int64
}

func newAdmissionGate(maxQueue int, queueTimeout time.Duration) *admissionGate {
	if maxQueue < 0 {
		maxQueue = 0
	}
	if queueTimeout < 0 {
		queueTimeout = 0
	}
	return &admissionGate{
		maxQueue:     maxQueue,
		queueTimeout: queueTimeout,
	}
}

// Acquire acquires the single execution slot or waits in strict FIFO order up to maxQueue.
// Returns errServerBusy if busy and queue is full (or maxQueue == 0), errQueueTimeout if
// queueTimeout elapses while waiting, or ctx.Err() if ctx is canceled while waiting.
func (g *admissionGate) Acquire(ctx context.Context) (func(), error) {
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}

	g.mu.Lock()
	if !g.active && len(g.waiters) == 0 {
		g.active = true
		g.mu.Unlock()
		return g.makeRelease(), nil
	}
	if g.maxQueue == 0 || len(g.waiters) >= g.maxQueue {
		g.mu.Unlock()
		g.rejected.Add(1)
		return nil, errServerBusy
	}

	w := &gateWaiter{granted: make(chan struct{}, 1)}
	g.waiters = append(g.waiters, w)
	g.mu.Unlock()

	var ctxDone <-chan struct{}
	if ctx != nil {
		ctxDone = ctx.Done()
	}
	var timer *time.Timer
	var timeoutCh <-chan time.Time
	if g.queueTimeout > 0 {
		timer = time.NewTimer(g.queueTimeout)
		timeoutCh = timer.C
		defer func() {
			if !timer.Stop() {
				select {
				case <-timer.C:
				default:
				}
			}
		}()
	}

	select {
	case <-w.granted:
		rel := g.makeRelease()
		if ctx != nil {
			if err := ctx.Err(); err != nil {
				rel()
				return nil, err
			}
		}
		return rel, nil

	case <-ctxDone:
		g.mu.Lock()
		if w.done {
			// Baton was already passed to w before we locked; forward it immediately.
			g.releaseLocked()
			g.mu.Unlock()
			return nil, ctx.Err()
		}
		w.done = true
		g.removeWaiterLocked(w)
		g.mu.Unlock()
		return nil, ctx.Err()

	case <-timeoutCh:
		g.mu.Lock()
		if w.done {
			// Baton arrived right as timeout fired; forward it so the slot is never leaked.
			g.releaseLocked()
			g.mu.Unlock()
			g.timedOut.Add(1)
			return nil, errQueueTimeout
		}
		w.done = true
		g.removeWaiterLocked(w)
		g.mu.Unlock()
		g.timedOut.Add(1)
		return nil, errQueueTimeout
	}
}

func (g *admissionGate) makeRelease() func() {
	var once sync.Once
	return func() {
		once.Do(func() {
			g.mu.Lock()
			g.releaseLocked()
			g.mu.Unlock()
		})
	}
}

// releaseLocked passes the active execution baton directly to the head FIFO waiter
// (keeping g.active = true so newcomers cannot barge ahead) or marks the gate idle.
func (g *admissionGate) releaseLocked() {
	for len(g.waiters) > 0 {
		head := g.waiters[0]
		g.waiters[0] = nil
		g.waiters = g.waiters[1:]
		if head.done {
			continue
		}
		head.done = true
		head.granted <- struct{}{}
		return
	}
	g.active = false
}

func (g *admissionGate) removeWaiterLocked(target *gateWaiter) {
	for i, w := range g.waiters {
		if w == target {
			copy(g.waiters[i:], g.waiters[i+1:])
			g.waiters[len(g.waiters)-1] = nil
			g.waiters = g.waiters[:len(g.waiters)-1]
			return
		}
	}
}

func (g *admissionGate) Stats() gateStats {
	g.mu.Lock()
	act := 0
	if g.active {
		act = 1
	}
	waiting := len(g.waiters)
	maxQ := g.maxQueue
	g.mu.Unlock()
	return gateStats{
		Active:   act,
		Waiting:  waiting,
		MaxQueue: maxQ,
		Rejected: g.rejected.Load(),
		TimedOut: g.timedOut.Load(),
	}
}
