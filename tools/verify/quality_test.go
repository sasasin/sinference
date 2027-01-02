package main

import (
	"path/filepath"
	"testing"

	coreverify "github.com/sasasin/sinference-core/verify"
)

func TestQualityStructuralLimits(t *testing.T) {
	root := filepath.Join("..", "..")
	violations, err := coreverify.CheckStructuralLimits(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestQualityGolangciConfig(t *testing.T) {
	root := filepath.Join("..", "..")
	violations, err := coreverify.CheckGolangciConfig(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestQualityNoNolint(t *testing.T) {
	root := filepath.Join("..", "..")
	violations, err := coreverify.FindNolintViolations(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}

func TestQualityNoInternalFmtPrint(t *testing.T) {
	root := filepath.Join("..", "..")
	violations, err := coreverify.FindInternalFmtPrintViolations(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range violations {
		t.Errorf("%s", v)
	}
}
