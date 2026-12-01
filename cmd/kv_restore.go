package cmd

import (
	"bytes"
	"fmt"
	"os"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"
	"gopkg.in/yaml.v3"
)

// kvRestoreConfigPath is --kv-restore-config, shared by run and replay: the HotStorage '26
// restore-versus-recompute policy for the engine's CPU-tier hits (offloading.Restore). Unset is
// vLLM's own behaviour, restore every hit, and output is unchanged (INV-6). The engine validates
// the policy (its name, the SLO pair) when it is installed; the host names no engine type.
// kvRestore is what reaches the engine: the policy, the recompute rate in tokens/s and io_aware's
// SLO (both 0: none).
type kvRestore struct {
	Policy                  string
	RecomputeTokensPerSec   float64
	P95Seconds, RequestRate float64
}

var kvRestoreConfigPath string

func registerKVRestoreFlags(cmd *cobra.Command) {
	cmd.Flags().StringVar(&kvRestoreConfigPath, "kv-restore-config", "",
		"Strict-YAML restore-versus-recompute policy for KV offload hits (policy: restore | recompute | io_aware); "+
			"requires the scenario's kv_offload. See docs/guide/energy.md.")
}

// kvRestoreFile is the --kv-restore-config file. peak_tflops, active_params_b and gpu_eta give
// the GPU's recompute rate as the HS simulator does (GPU.gpu_compute_band); p95_seconds and
// request_rate, set together, enable io_aware's best-effort fallback.
type kvRestoreFile struct {
	Policy        string   `yaml:"policy"`
	PeakTFLOPS    float64  `yaml:"peak_tflops"`
	ActiveParamsB float64  `yaml:"active_params_b"`
	GPUEta        *float64 `yaml:"gpu_eta"`
	P95Seconds    float64  `yaml:"p95_seconds"`
	RequestRate   float64  `yaml:"request_rate"`
}

// loadKVRestore reads a policy for an instance of tp GPUs.
func loadKVRestore(path string, tp int) (kvRestore, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return kvRestore{}, err
	}
	var f kvRestoreFile
	dec := yaml.NewDecoder(bytes.NewReader(raw))
	dec.KnownFields(true)
	if err := dec.Decode(&f); err != nil {
		return kvRestore{}, fmt.Errorf("kv restore config %s: %w", path, err)
	}
	eta := 0.5 // the HS simulator's ModelPreset default
	if f.GPUEta != nil {
		eta = *f.GPUEta
	}
	if !(f.PeakTFLOPS > 0 && f.ActiveParamsB > 0 && eta > 0 && eta <= 1) {
		return kvRestore{}, fmt.Errorf("kv restore config %s: needs peak_tflops > 0, active_params_b > 0 "+
			"and gpu_eta in (0, 1]", path)
	}
	return kvRestore{Policy: f.Policy, P95Seconds: f.P95Seconds, RequestRate: f.RequestRate,
		RecomputeTokensPerSec: f.PeakTFLOPS * 1e12 * float64(tp) * eta / (2 * f.ActiveParamsB * 1e9)}, nil
}

// kvRestoreFor loads --kv-restore-config for an instance of tp GPUs, nil when unset.
func kvRestoreFor(tp int) *kvRestore {
	if kvRestoreConfigPath == "" {
		return nil
	}
	r, err := loadKVRestore(kvRestoreConfigPath, tp)
	if err != nil {
		logrus.Fatalf("%v", err)
	}
	return &r
}

// applyKVRestore installs r on eng, refusing an engine that takes none or rejects it.
func applyKVRestore(eng any, r *kvRestore) error {
	if r == nil {
		return nil
	}
	s, ok := eng.(interface {
		SetRestorePolicy(policy string, recomputeTokensPerSec, p95Seconds, requestRate float64) error
	})
	if !ok {
		return fmt.Errorf("--kv-restore-config: the engine takes no restore policy")
	}
	if err := s.SetRestorePolicy(r.Policy, r.RecomputeTokensPerSec, r.P95Seconds, r.RequestRate); err != nil {
		return fmt.Errorf("--kv-restore-config: %w", err)
	}
	return nil
}
