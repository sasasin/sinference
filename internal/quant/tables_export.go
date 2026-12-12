package quant

// Exported read-only table accessors for GPU LUT upload and CPU AVX2 kernels.
func IQ2XXSGrid() *[256]uint64 { return &iq2xxsGrid }
func IQ2SGrid() *[1024]uint64  { return &iq2sGrid }
func KSignsIQ2XS() *[128]uint8 { return &ksignsIQ2XS }
func KMaskIQ2XS() *[8]uint8    { return &kmaskIQ2XS }
func KValuesIQ4NL() *[16]int8  { return &kvaluesIQ4NL }
