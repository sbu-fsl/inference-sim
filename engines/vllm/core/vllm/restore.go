// Original to blis-vllm.

package vllm

import (
	"errors"

	"github.com/inference-sim/inference-sim/substrate/contracts/engine"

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
	bs := e.off.blockSize
	r.LoadSeconds = func(tokens int) float64 {
		d, _ := e.TransferTime(engine.Transfer{Kind: engine.TransferLoad, Tier: "cpu", Tokens: tokens,
			Blocks: (tokens + bs - 1) / bs})
		return float64(d) / 1e6
	}
	return e.off.conn.SetRestore(&r)
}
