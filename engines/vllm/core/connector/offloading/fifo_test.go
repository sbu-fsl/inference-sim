// Original to blis-vllm.

package offloading

import (
	"slices"
	"testing"
)

// fill stores keys one at a time for one request, each store completing.
func fill(m *cpuManager, a *reqAccess, keys ...Key) {
	for _, k := range keys {
		if _, _, _, ok := m.prepareStore([]Key{k}, a); !ok {
			panic("fill: store refused")
		}
		m.completeStore([]Key{k}, true)
	}
}

// A hit refreshes a chunk under LRU but not under FIFO: with two chunks cached and the older one
// loaded by a later request, the next store evicts the newer one under LRU and the older one
// under FIFO. The hit counts either through the loading request's access (its key positions) or
// through its finish.
func TestFIFOEvictsOldestInsertEvenAfterAHit(t *testing.T) {
	a, b, c := makeKey([]byte{1}, 0), makeKey([]byte{2}, 0), makeKey([]byte{3}, 0)
	for _, finish := range []bool{false, true} {
		for _, tc := range []struct {
			fifo bool
			want Key
		}{{false, b}, {true, a}} {
			m := newCPUManager(2)
			m.lru.fifo = tc.fifo
			fill(m, newReqAccess(), a, b)
			r := newReqAccess()
			r.positions[a] = 0
			m.prepareLoad([]Key{a}, r)
			m.completeLoad([]Key{a})
			if finish {
				m.requestFinished(r)
			}
			_, _, evicted, ok := m.prepareStore([]Key{c}, newReqAccess())
			if !ok || !slices.Equal(evicted, []Key{tc.want}) {
				t.Errorf("finish=%v fifo=%v: evicted %x (ok=%v), want %x", finish, tc.fifo, evicted, ok, tc.want)
			}
		}
	}
}

// One request's store of a prefix: LRU evicts its tail first (the request's shared rank at minus
// the position), FIFO its head (inserted first).
func TestFIFOEvictsAPrefixHeadFirst(t *testing.T) {
	a, b, c := makeKey([]byte{1}, 0), makeKey([]byte{2}, 0), makeKey([]byte{3}, 0)
	for _, tc := range []struct {
		fifo bool
		want Key
	}{{false, b}, {true, a}} {
		m := newCPUManager(2)
		m.lru.fifo = tc.fifo
		r := newReqAccess()
		r.positions[a], r.positions[b] = 0, 16
		m.prepareStore([]Key{a, b}, r)
		m.completeStore([]Key{a, b}, true)
		_, _, evicted, ok := m.prepareStore([]Key{c}, newReqAccess())
		if !ok || !slices.Equal(evicted, []Key{tc.want}) {
			t.Errorf("fifo=%v: evicted %x (ok=%v), want %x", tc.fifo, evicted, ok, tc.want)
		}
	}
}

// FIFO never evicts a chunk an in-flight load pins, even when it is the oldest.
func TestFIFOSkipsPinnedChunk(t *testing.T) {
	a, b, c := makeKey([]byte{1}, 0), makeKey([]byte{2}, 0), makeKey([]byte{3}, 0)
	m := newCPUManager(2)
	m.lru.fifo = true
	fill(m, newReqAccess(), a, b)
	m.prepareLoad([]Key{a}, newReqAccess())
	_, _, evicted, ok := m.prepareStore([]Key{c}, newReqAccess())
	if !ok || !slices.Equal(evicted, []Key{b}) {
		t.Errorf("evicted %x (ok=%v), want the unpinned %x", evicted, ok, b)
	}
}

func TestCheckAcceptsFIFO(t *testing.T) {
	if err := Check(Options{EvictionPolicy: "fifo"}); err != nil {
		t.Errorf("fifo: %v", err)
	}
	if err := Check(Options{EvictionPolicy: "arc"}); err == nil {
		t.Error("arc: want a refusal")
	}
}
