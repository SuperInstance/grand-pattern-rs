# Changelog

All notable changes to this project will be documented in this file.

## 0.2.0

- Acceleration is the change in velocity since the last tick, not over two ticks.
- `murmur`, graph ticks and `gc` keep perception and prediction entries paired, so `balance_check` holds.
- A non-finite perception is not recorded; `tick` returns NaN.

## [0.1.0] - 2025-01-01

### Added
- Fibonacci Dual-Direction Architecture core
- Grand Pattern tick engine with perception database
- Embedding-based pattern recognition
