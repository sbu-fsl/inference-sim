// Original to blis-vllm.

package offloading

import (
	"errors"
	"fmt"
	"math"
)

// Restore is a restore-versus-recompute policy for CPU-tier hits: of a request's hit tokens, how
// many to recompute on the GPU instead of loading. It ports the HotStorage '26 KV-cache policies
// (sbu-fsl/KVC-TierSim, simulator/core/policies): restore loads every hit (vLLM's own behaviour),
// recompute loads none, and io_aware balances the two paths so they finish together, falling back
// to a best-effort split when the balanced one breaks the stated SLO. vLLM has no such policy; it
// is a research extension, off unless Scheduler.SetRestore installs one.
type Restore struct {
	// Policy is restore, recompute or io_aware.
	Policy string
	// RecomputeTokensPerSec is the GPU's recompute rate (HS's Y).
	RecomputeTokensPerSec float64
	// LoadSeconds prices restoring cpu tokens held in the CPU tier and tier tokens held only in a
	// secondary tier (HS's restore time over its placement); the engine supplies its transfer
	// pricer.
	LoadSeconds func(cpu, tier int) float64
	// P95Seconds and RequestRate are HS's latency SLO and offered load. Both zero: io_aware takes
	// the balanced split alone.
	P95Seconds, RequestRate float64
}

// Validate refuses a policy that cannot decide.
func (r Restore) Validate() error {
	switch r.Policy {
	case "restore", "recompute", "io_aware":
	default:
		return fmt.Errorf("offloading: restore policy %q (known: restore, recompute, io_aware)", r.Policy)
	}
	if !(r.RecomputeTokensPerSec > 0) || math.IsInf(r.RecomputeTokensPerSec, 0) {
		return fmt.Errorf("offloading: restore policy needs a finite recompute rate > 0, got %v", r.RecomputeTokensPerSec)
	}
	if r.LoadSeconds == nil {
		return errors.New("offloading: restore policy has no load pricer")
	}
	if r.P95Seconds < 0 || r.RequestRate < 0 || math.IsNaN(r.P95Seconds) || math.IsNaN(r.RequestRate) ||
		(r.P95Seconds > 0) != (r.RequestRate > 0) {
		return fmt.Errorf("offloading: restore policy p95_seconds (%v) and request_rate (%v) are set together, > 0, or not at all",
			r.P95Seconds, r.RequestRate)
	}
	return nil
}

// reassigned is k, the hit tokens to recompute rather than load, for a request with hit tokens, the
// first cpu of them in the CPU tier and the rest in a secondary tier, and miss tokens it must compute
// anyway (HS's PolicyDecision, clamped to [0, hit]).
func (r Restore) reassigned(hit, miss, cpu int) float64 {
	switch r.Policy {
	case "restore":
		return 0
	case "recompute":
		return float64(hit)
	}
	h := hitCtx{hit: float64(hit), miss: float64(miss), y: r.RecomputeTokensPerSec, rate: r.RequestRate, p95: r.P95Seconds}
	h.x = math.Inf(1)
	if t := r.price(hit, cpu); t > 0 {
		h.x = float64(hit) / t
	}
	k := h.balanced()
	if h.p95 == 0 || h.violation(k) == 0 {
		return k
	}
	return h.bestEffort()
}

// hitCtx is HS's PolicyContext in tokens: x and y are the restore and recompute rates.
type hitCtx struct{ hit, miss, x, y, rate, p95 float64 }

func (h hitCtx) clamp(k float64) float64 { return max(0, min(h.hit, k)) }

// times is (storage_time, recompute_time) for k (PolicyContext.allocation).
func (h hitCtx) times(k float64) (float64, float64) {
	k = h.clamp(k)
	return (h.hit - k) / h.x, (h.miss + k) / h.y
}

// violation is PolicyContext.max_violation.
func (h hitCtx) violation(k float64) float64 {
	st, rt := h.times(k)
	return max((max(st, rt)/h.p95)-1, h.rate*rt-1, h.rate*st-1, 0)
}

// balanced is IOAwarePolicy._balanced_k: k = N·Y/(X+Y) − M.
func (h hitCtx) balanced() float64 {
	if h.hit <= 0 {
		return 0
	}
	if math.IsInf(h.x, 1) {
		return 0 // a free restore: recompute nothing
	}
	return h.clamp((h.hit+h.miss)*h.y/(h.y+h.x) - h.miss)
}

// bestEffort is IOAwarePolicy._best_effort_k: of the endpoints, the balanced point and the points
// where one constraint is tight, the k with the least worst violation, then the least total time.
func (h hitCtx) bestEffort() float64 {
	n := h.hit + h.miss
	cands := []float64{0, h.hit, h.balanced(), h.y/h.rate - h.miss, h.p95*h.y - h.miss}
	if !math.IsInf(h.x, 1) {
		cands = append(cands, n-h.miss-h.x/h.rate, n-h.miss-h.p95*h.x)
	}
	best, bestScore, bestTime := 0.0, math.Inf(1), math.Inf(1)
	for _, c := range cands {
		k := h.clamp(c)
		st, rt := h.times(k)
		score, total := h.violation(k), max(st, rt)
		if score < bestScore || (score == bestScore && total < bestTime) {
			best, bestScore, bestTime = k, score, total
		}
	}
	return best
}

// price is the restore time of the first tokens of a hit whose first cpu tokens are in the CPU tier:
// X over HS's placement (engine._effective_storage_throughput), the CPU tier's tokens at its load
// alone and the rest at a secondary tier's read plus the load.
func (r Restore) price(tokens, cpu int) float64 {
	c := min(max(cpu, 0), tokens)
	return r.LoadSeconds(c, tokens-c)
}

// loadBound is the most the policy loads of the remaining tokens past the local hit, the first cpu
// of them in the CPU tier, known before the lookup: -1 (unbounded) for restore, 0 for recompute, and
// for io_aware the balanced load N'·X/(X+Y), since hit − k = (hit + miss)·X/(X+Y) does not depend
// on how the remaining tokens split into hits and misses. A free load (X infinite) is unbounded.
// ponytail: X is priced over all N' as if each were a hit, so tokens past the CPU-resident run are
// priced as secondary-tier hits; that only lowers the bound, and capLoad reprices the actual hit.
func (r Restore) loadBound(remaining, cpu int) int {
	switch r.Policy {
	case "restore":
		return -1
	case "recompute":
		return 0
	}
	t := r.price(remaining, cpu)
	if remaining <= 0 || t <= 0 {
		return -1
	}
	x := float64(remaining) / t
	return int(math.Floor(float64(remaining) * x / (x + r.RecomputeTokensPerSec)))
}

// loadLimit is the lookup's bound on the tokens it loads: the request's max_load_tokens and the
// policy's, the tighter one; -1 when neither bounds it.
func (st *reqState) loadLimit() int {
	switch {
	case st.policyLoad < 0:
		return st.maxLoad
	case st.maxLoad < 0:
		return st.policyLoad
	}
	return min(st.maxLoad, st.policyLoad)
}

// SetRestore installs a restore-versus-recompute policy; nil removes it (vLLM's behaviour, load
// every hit). Refused beside a sliding-window group, whose window lookup (windowLookup) loads a
// suffix the cap does not model.
func (s *Scheduler) SetRestore(r *Restore) error {
	if r == nil {
		s.restore = nil
		return nil
	}
	if err := r.Validate(); err != nil {
		return err
	}
	if len(s.swa) > 0 {
		return errors.New("offloading: a restore policy beside a sliding-window KV cache group is not modelled")
	}
	c := *r
	s.restore = &c
	return nil
}

// capLoad is the tokens to load of a request's hit, past its local (GPU) hit, under the policy:
// the hit less the k the policy recomputes, ending on a chunk boundary, and nothing under a chunk.
// cpu is how many of the hit's leading tokens are in the CPU tier (cpuResident).
// ponytail: the loaded part is the hit's head (a prefix must be contiguous), priced at the hit's
// blended rate as HS prices it, not at the rate of the head alone.
func (s *Scheduler) capLoad(local, hit, miss, cpu int) int {
	load := int(math.Floor(float64(hit) - s.restore.reassigned(hit, miss, cpu)))
	end := (local + max(load, 0)) / s.alignment * s.alignment
	if load = end - local; load < s.alignment {
		return 0
	}
	return min(load, hit)
}

// cpuResident is how many of the request's tokens past its local hit lead off in the CPU tier, the
// shortest run over the full-attention groups. It reads the CPU tier's map alone, so it starts no
// promotion and touches no LRU order; read before the lookup, it is the hit's placement before the
// lookup promotes secondary-tier chunks into the CPU tier.
func (s *Scheduler) cpuResident(st *reqState) int {
	if len(s.full) == 0 {
		return 0
	}
	n := st.req.NumTokens() - st.localHit
	for _, gi := range s.full {
		tpc := s.groups[gi].tokensPerChunk
		keys := st.groups[gi].keys
		i := min(st.localHit/tpc, len(keys))
		for i < len(keys) && s.cpu.lookup(keys[i]) != miss {
			i++
		}
		n = min(n, i*tpc-st.localHit)
	}
	return max(n, 0)
}
