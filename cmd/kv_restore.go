package cmd

import (
	"bytes"
	"fmt"
	"os"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"
	"gopkg.in/yaml.v3"

	"github.com/inference-sim/inference-sim/engines/vllm/core/connector/offloading"
)

// kvRestoreConfigPath is --kv-restore-config, shared by run and replay: the HotStorage '26
// restore-versus-recompute policy for the engine's CPU-tier hits (offloading.Restore). Unset is
// vLLM's own behaviour, restore every hit, and output is unchanged (INV-6).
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

// loadKVRestore reads a policy for an instance of tp GPUs. The engine fills its load pricer.
func loadKVRestore(path string, tp int) (offloading.Restore, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return offloading.Restore{}, err
	}
	var f kvRestoreFile
	dec := yaml.NewDecoder(bytes.NewReader(raw))
	dec.KnownFields(true)
	if err := dec.Decode(&f); err != nil {
		return offloading.Restore{}, fmt.Errorf("kv restore config %s: %w", path, err)
	}
	eta := 0.5 // the HS simulator's ModelPreset default
	if f.GPUEta != nil {
		eta = *f.GPUEta
	}
	if !(f.PeakTFLOPS > 0 && f.ActiveParamsB > 0 && eta > 0 && eta <= 1) {
		return offloading.Restore{}, fmt.Errorf("kv restore config %s: needs peak_tflops > 0, active_params_b > 0 "+
			"and gpu_eta in (0, 1]", path)
	}
	r := offloading.Restore{Policy: f.Policy, P95Seconds: f.P95Seconds, RequestRate: f.RequestRate,
		RecomputeTokensPerSec: f.PeakTFLOPS * 1e12 * float64(tp) * eta / (2 * f.ActiveParamsB * 1e9),
		LoadSeconds:           func(int) float64 { return 0 }} // validated here; the engine replaces it
	if err := r.Validate(); err != nil {
		return offloading.Restore{}, fmt.Errorf("kv restore config %s: %w", path, err)
	}
	return r, nil
}

// kvRestoreFor loads --kv-restore-config for an instance of tp GPUs, nil when unset.
func kvRestoreFor(tp int) *offloading.Restore {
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
func applyKVRestore(eng any, r *offloading.Restore) error {
	if r == nil {
		return nil
	}
	s, ok := eng.(interface {
		SetRestorePolicy(offloading.Restore) error
	})
	if !ok {
		return fmt.Errorf("--kv-restore-config: the engine takes no restore policy")
	}
	if err := s.SetRestorePolicy(*r); err != nil {
		return fmt.Errorf("--kv-restore-config: %w", err)
	}
	return nil
}
