# API Reference

### Top-level functions

```python
multi_turboquant.compress(x, config, which="k", layer_idx=0)
multi_turboquant.decompress(compressed, dtype=torch.float16)
multi_turboquant.get_method(CacheMethod.TURBO3)
multi_turboquant.get_preset("balanced")
multi_turboquant.list_presets()
multi_turboquant.recommend_preset(vram_gb, model_size_b, context_length)
multi_turboquant.registered_methods()
multi_turboquant.plan_agents(gpus, model_params_b, desired_agents, desired_context)
multi_turboquant.plan_scenarios(gpus, model_params_b, model_quant)
```

### Integration functions

```python
multi_turboquant.integration.get_llamacpp_args(config)
multi_turboquant.integration.get_llamacpp_command(
    config,
    model_path,
    port,
    fork_profile="godzilla",
    speculative=LlamaCppSpeculativeConfig(...),
)
multi_turboquant.integration.LlamaCppProfile
multi_turboquant.integration.LlamaCppSpeculativeConfig
multi_turboquant.integration.inspect_godzilla_checkout(path)
multi_turboquant.integration.plan_godzilla_triattention(checkout, gguf, ...)
multi_turboquant.integration.plan_godzilla_gigatoken(target, action="prepare")
multi_turboquant.integration.prepare_godzilla_gigatoken(plan, confirmed=True)
multi_turboquant.integration.build_godzilla_gigatoken(plan, confirmed=True)
multi_turboquant.integration.verify_godzilla_gigatoken(plan)
multi_turboquant.integration.patch_vllm(config)
multi_turboquant.integration.is_vllm_patched()
multi_turboquant.integration.LMCacheIntegrationConfig(...)
multi_turboquant.integration.build_lmcache_launch_plan(config)
multi_turboquant.integration.BridgeAdapter(config)
```

### Optional optimization functions

```python
multi_turboquant.optimizations.create_builtin_registry()
multi_turboquant.optimizations.detect_optimization_context(engine="vllm")
multi_turboquant.optimizations.plan_optimizations(["lmcache"], context)
multi_turboquant.optimizations.inspect_profile_source("fastdms", path)
multi_turboquant.optimizations.build_composition_matrix()
multi_turboquant.optimizations.plan_execution_profile(profile_id, host, ...)
multi_turboquant.optimizations.route_workload(request, host)
multi_turboquant.benchmark.simulate_capacity(shape, scenario, policy)
multi_turboquant.benchmark.run_local_benchmark(manifest, runner)
multi_turboquant.benchmark.compare_results(baseline, candidate)
```

### Hardware functions

```python
multi_turboquant.hardware.detect_gpus()
multi_turboquant.hardware.detect_platform()
multi_turboquant.hardware.get_cuda_visible_devices_for_primary(gpus)
multi_turboquant.hardware.get_build_instructions(platform)
multi_turboquant.hardware.get_recommended_engine(platform)
```

### Calibration functions

```python
multi_turboquant.calibration.generate_turboquant_metadata(model_path, recipe)
multi_turboquant.calibration.generate_triattention_stats(model, tokenizer, prompts)
multi_turboquant.calibration.CALIBRATION_CORPUS_SCHEMA_VERSION
multi_turboquant.calibration.generate_calibration_text(output_path, target_tokens=2048)
multi_turboquant.calibration.convert_official_triattention_stats(input_path, output_path, ...)
multi_turboquant.calibration.convert_domvox_triattention_stats(input_path, output_path, ...)
multi_turboquant.calibration.calibrate_domvox_triattention_for_godzilla(...)
multi_turboquant.calibration.inspect_domvox_triattention_checkout(path)
multi_turboquant.calibration.inspect_domvox_triattention_file(path)
multi_turboquant.calibration.select_compatible_calibration_python(...)
multi_turboquant.calibration.auto_calibrate(config, model_path)
```

`generate_calibration_text` returns the output path, requested-token target,
character count, reuse flag, generic-data flag, and corpus schema. It refuses
unrelated or incomplete existing files and does not clobber concurrent writers.

`select_compatible_calibration_python` performs bounded, isolated import probes
and returns the selected lexical interpreter plus every attempted candidate and
its module-level report. Failed Godzilla jobs use
`multi_turboquant.integration.collect_godzilla_calibration_diagnostics(...)` to
build the redacted process, path, interpreter, source, toolchain, and recovery
bundle shown by the dashboard.

### Compatibility functions

```python
multi_turboquant.compatibility.check_config(config, platform, fork_profile="godzilla")
multi_turboquant.compatibility.get_available_methods(platform, fork_profile="godzilla")
multi_turboquant.compatibility.get_recommended_config(platform)
multi_turboquant.compatibility.get_cmake_flags(platform)
```
