package cpuexec

import "github.com/sasasin/sinference-core/osenv"

// CPUTopology aliases osenv.CPUTopology for callers using cpuexec.
type CPUTopology = osenv.CPUTopology

func DetectCPUTopology() CPUTopology { return osenv.DetectCPUTopology() }

func ParseAuxCPUs(spec string, numWorkers int) ([]int, error) {
	return osenv.ParseAuxCPUs(spec, numWorkers)
}

func PinCurrentThreadToCore(core int) func() { return osenv.PinCurrentThreadToCore(core) }

func PinCurrentThreadToCPUs(cpus []int) func() { return osenv.PinCurrentThreadToCPUs(cpus) }
