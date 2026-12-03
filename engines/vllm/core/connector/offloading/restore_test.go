// Original to blis-vllm.

package offloading

import (
	"math"
	"testing"
)

// linear is a restore pricer at x tokens/s, the HS simulator's storage throughput.
func linear(x float64) func(int, int) float64 {
	return func(cpu, tier int) float64 { return float64(cpu+tier) / x }
}

// The io_aware decision matches the HS'26 simulator (sbu-fsl/KVC-TierSim simulator/core/policies,
// io_aware.py + core.py evaluate) on the same inputs; wants were computed by that Python code.
func TestRestoreMatchesHS(t *testing.T) {
	for _, c := range []struct {
		hit, miss       int
		x, y, rate, p95 float64
		want            float64
	}{
		{80, 20, 50, 30, 1e-9, 1e9, 17.5},                // balanced
		{100, 0, 10, 90, 1e-9, 1e9, 90},                  // recompute is faster
		{10, 90, 1000, 1, 1e-9, 1e9, 0},                  // restore is faster: clamped at 0
		{900, 100, 200, 100, 0.5, 2, 233.33333333333331}, // SLO pressure: best effort
		{450, 50, 80, 120, 0.2, 3, 250},                  // balanced passes the SLO
	} {
		r := Restore{Policy: "io_aware", RecomputeTokensPerSec: c.y, LoadSeconds: linear(c.x),
			P95Seconds: c.p95, RequestRate: c.rate}
		if got := r.reassigned(c.hit, c.miss, 0); math.Abs(got-c.want) > 1e-9 {
			t.Errorf("io_aware hit=%d miss=%d X=%v Y=%v: k = %v, HS says %v", c.hit, c.miss, c.x, c.y, got, c.want)
		}
	}
	// No SLO stated: the balanced split alone, whatever it violates.
	r := Restore{Policy: "io_aware", RecomputeTokensPerSec: 100, LoadSeconds: linear(200)}
	if got := r.reassigned(900, 100, 0); math.Abs(got-(1000.0*100/300-100)) > 1e-9 {
		t.Errorf("io_aware without SLO: k = %v, want the balanced %v", got, 1000.0*100/300-100)
	}
	// The fixed policies.
	if got := (Restore{Policy: "restore", RecomputeTokensPerSec: 1, LoadSeconds: linear(1)}).reassigned(40, 5, 0); got != 0 {
		t.Errorf("restore: k = %v, want 0", got)
	}
	if got := (Restore{Policy: "recompute", RecomputeTokensPerSec: 1, LoadSeconds: linear(1)}).reassigned(40, 5, 0); got != 40 {
		t.Errorf("recompute: k = %v, want every hit (40)", got)
	}
}

func TestRestoreValidate(t *testing.T) {
	ok := Restore{Policy: "io_aware", RecomputeTokensPerSec: 1, LoadSeconds: linear(1)}
	if err := ok.Validate(); err != nil {
		t.Fatalf("valid policy refused: %v", err)
	}
	for name, mut := range map[string]func(*Restore){
		"unknown policy":   func(r *Restore) { r.Policy = "lru" },
		"zero Y":           func(r *Restore) { r.RecomputeTokensPerSec = 0 },
		"NaN Y":            func(r *Restore) { r.RecomputeTokensPerSec = math.NaN() },
		"no load pricer":   func(r *Restore) { r.LoadSeconds = nil },
		"p95 without rate": func(r *Restore) { r.P95Seconds = 2 },
		"negative rate":    func(r *Restore) { r.RequestRate, r.P95Seconds = -1, 2 },
	} {
		r := ok
		mut(&r)
		if err := r.Validate(); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// capLoad keeps the load a whole number of chunks ending on a chunk boundary, never more than the
// hit, and none at all below one chunk (vLLM loads nothing then, scheduler.py:818-821@5df63a72).
func TestCapLoadTokens(t *testing.T) {
	newS := func(r Restore) *Scheduler {
		// One full-attention group of 16-token blocks, two blocks a chunk: 32-token chunks.
		s, err := New(Config{Groups: []Group{{BlockSize: 16}}, BlocksPerChunk: 2, TokensPerHash: 16, NumChunks: 8})
		if err != nil {
			t.Fatal(err)
		}
		if err := s.SetRestore(&r); err != nil {
			t.Fatal(err)
		}
		return s
	}
	same := linear(100) // X == Y == 100 tokens/s
	for _, c := range []struct {
		name                   string
		policy                 string
		local, hit, miss, want int
	}{
		{"restore loads every hit", "restore", 0, 96, 4, 96},
		{"recompute loads nothing", "recompute", 0, 96, 4, 0},
		{"io_aware: k=46 of 96, load 50 floored to a chunk", "io_aware", 0, 96, 4, 32},
		{"io_aware: the cap falls under one chunk past the local hit", "io_aware", 16, 48, 0, 0},
		{"io_aware: chunk boundary is absolute, not relative to the local hit", "io_aware", 16, 112, 0, 48},
	} {
		s := newS(Restore{Policy: c.policy, RecomputeTokensPerSec: 100, LoadSeconds: same})
		if got := s.capLoad(c.local, c.hit, c.miss, 0); got != c.want {
			t.Errorf("%s: capLoad(%d, %d, %d) = %d, want %d", c.name, c.local, c.hit, c.miss, got, c.want)
		}
	}
}

func TestSetRestoreRefusals(t *testing.T) {
	s, err := New(Config{Groups: []Group{{BlockSize: 16}}, TokensPerHash: 16, NumChunks: 8})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.SetRestore(&Restore{Policy: "nope"}); err == nil {
		t.Error("an invalid policy was installed")
	}
	if err := s.SetRestore(nil); err != nil {
		t.Errorf("nil (off) refused: %v", err)
	}
	swa, err := New(Config{Groups: []Group{{BlockSize: 16}, {BlockSize: 16, Window: 32}}, TokensPerHash: 16, NumChunks: 8})
	if err != nil {
		t.Fatal(err)
	}
	if err := swa.SetRestore(&Restore{Policy: "recompute", RecomputeTokensPerSec: 1, LoadSeconds: linear(1)}); err == nil {
		t.Error("a policy was installed beside a sliding-window group, whose window lookup it does not model")
	}
}

// loadBound is the most a policy would load of the tokens past the local hit, known before the
// lookup: restore unbounded (-1), recompute none, io_aware the balanced N'·X/(X+Y), which does
// not depend on how many of them turn out to be hits.
func TestRestoreLoadBound(t *testing.T) {
	r := Restore{RecomputeTokensPerSec: 100, LoadSeconds: linear(300)}
	for policy, want := range map[string]int{"restore": -1, "recompute": 0, "io_aware": 75} {
		r.Policy = policy
		if got := r.loadBound(100, 0); got != want {
			t.Errorf("%s: loadBound(100) = %d, want %d", policy, got, want)
		}
	}
	free := Restore{Policy: "io_aware", RecomputeTokensPerSec: 100, LoadSeconds: func(int, int) float64 { return 0 }}
	if got := free.loadBound(100, 0); got != -1 {
		t.Errorf("a free load: loadBound = %d, want unbounded (-1)", got)
	}
}

// io_aware's restore rate X is HS's over the hit's placement (engine._effective_storage_throughput):
// with CPU-tier tokens at 1000/s and secondary-tier tokens at 100/s and Y = 100/s, 1000 tokens all
// in the CPU tier balance at X = 1000, all on disk at X = 100, and half and half at the blended
// X = 1000/(500/1000 + 500/100).
func TestRestorePricesHitsByPlacement(t *testing.T) {
	r := Restore{Policy: "io_aware", RecomputeTokensPerSec: 100,
		LoadSeconds: func(cpu, tier int) float64 { return float64(cpu)/1000 + float64(tier)/100 }}
	blend := 1000 / 5.5
	for _, c := range []struct {
		cpu       int
		bound     int
		reassignK float64
	}{
		{1000, 909, 1000 * 100 / 1100.0},
		{0, 500, 500},
		{500, int(1000 * blend / (blend + 100)), 1000 * 100 / (blend + 100)},
		{5000, 909, 1000 * 100 / 1100.0}, // more CPU-resident tokens than the hit: the hit's own
	} {
		if got := r.loadBound(1000, c.cpu); got != c.bound {
			t.Errorf("cpu %d: loadBound = %d, want %d", c.cpu, got, c.bound)
		}
		if got := r.reassigned(1000, 0, c.cpu); math.Abs(got-c.reassignK) > 1e-9 {
			t.Errorf("cpu %d: reassigned = %v, want %v", c.cpu, got, c.reassignK)
		}
	}
}
