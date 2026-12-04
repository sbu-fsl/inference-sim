// Original to blis-vllm.

package vllm

import (
	"errors"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"
	"github.com/inference-sim/inference-sim/substrate/contracts/engine/plan"
	"github.com/inference-sim/inference-sim/substrate/contracts/units"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/offloading"
)

// SetRestorePolicy installs a restore-versus-recompute policy on the engine's OffloadingConnector
// (offloading.Restore, a research extension; vLLM has none): policy restore, recompute or
// io_aware, the GPU's recompute rate in tokens/s, and io_aware's optional SLO (both 0: none). The
// engine supplies the policy's load pricer from its own transfer pricing. Refused when the engine
// runs no kv_offload, its pricer prices no transfer, or the policy is invalid. A simulator reads
// it by type-asserting interface{ SetRestorePolicy(string, float64, float64, float64) error } on
// the engine.Engine, so the host needs no engine type.
func (e *Engine) SetRestorePolicy(policy string, recomputeTokensPerSec, p95Seconds, requestRate float64) error {
	r := offloading.Restore{Policy: policy, RecomputeTokensPerSec: recomputeTokensPerSec,
		P95Seconds: p95Seconds, RequestRate: requestRate}
	if e.off == nil {
		return errors.New("vllm: a restore policy needs kv_offload (the OffloadingConnector's CPU tier)")
	}
	if _, ok := e.pricer.(TransferPricer); !ok {
		return errors.New("vllm: a restore policy needs the pricer to price CPU-tier loads")
	}
	r.LoadSeconds = e.restoreLoadSeconds
	return e.off.conn.SetRestore(&r)
}

// restoreLoadSeconds prices restoring cpu tokens held in the CPU tier and tier tokens held only in a
// secondary tier, as the HS simulator prices a hit over its placement: the CPU-to-GPU load of them
// all, plus, for the tier tokens, the first secondary tier's read of their chunks (HS's disk path,
// 1/(b/disk_bw + b/link_bw)). Without a secondary tier every token is priced as CPU-resident.
func (e *Engine) restoreLoadSeconds(cpu, tier int) float64 {
	bs := e.off.blockSize
	tokens := cpu + tier
	blocks := (tokens + bs - 1) / bs
	d, _ := e.TransferTime(engine.Transfer{Kind: engine.TransferLoad, Tier: "cpu", Tokens: tokens, Blocks: blocks})
	if ts := e.off.tiers; ts != nil && len(ts.tiers) > 0 && tier > 0 {
		tokens, blocks := tier, (tier+bs-1)/bs
		t0 := ts.tiers[0]
		read, ok := tierTransferTime(e.pricer, engine.Transfer{Kind: engine.TransferLoad, Tier: t0.label, Tokens: tokens,
			Blocks: blocks, Move: plan.Transfer{Tokens: units.Tokens(tokens), Tier: t0.device, Kind: plan.TransferFromTier}},
			int64((blocks+ts.blocksPerChunk-1)/ts.blocksPerChunk)*ts.chunkBytes)
		if ok {
			d += read
		}
	}
	return float64(d) / 1e6
}
