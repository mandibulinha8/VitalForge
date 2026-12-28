from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import load_sources, scan, write_jsonl
from .embeddings import embed_text, embedding_cache
from .llm_describe import describe_dataset
from .ml_features import prepare
from .pipeline import (
    build_folder_render_plan,
    build_render_plan,
    enrich_audio,
    read_jsonl,
    write_render_plan,
)
from .resource_selector import train_resource_selector
from .resources import build_resource_catalog


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vital-dataset")
    subparsers = parser.add_subparsers(dest="command", required=True)
    command = subparsers.add_parser("scan", help="analiza una carpeta de presets .vital")
    command.add_argument("root", type=Path)
    command.add_argument("--output", "-o", type=Path, required=True)
    command.add_argument("--sources", type=Path, default=Path("data/sources.json"))
    command.add_argument("--errors", type=Path)

    render_plan = subparsers.add_parser(
        "render-plan", help="crea el plan MIDI/WAV reproducible para un host Vital"
    )
    render_plan.add_argument("dataset", type=Path)
    render_plan.add_argument("--audio-root", type=Path, default=Path("data/audio"))
    render_plan.add_argument("--output", "-o", type=Path, required=True)

    analyze = subparsers.add_parser("analyze-audio", help="añade características de los WAV")
    analyze.add_argument("dataset", type=Path)
    analyze.add_argument("--audio-root", type=Path, default=Path("data/audio"))
    analyze.add_argument("--output", "-o", type=Path, required=True)
    analyze.add_argument("--errors", type=Path)

    describe = subparsers.add_parser(
        "describe", help="redacta descripciones inglesas con un LLM local compatible con OpenAI"
    )
    describe.add_argument("dataset", type=Path)
    describe.add_argument("--base-url", default="http://127.0.0.1:8080")
    describe.add_argument("--model", required=True)
    describe.add_argument("--output", "-o", type=Path, required=True)
    describe.add_argument("--errors", type=Path)
    describe.add_argument("--limit", type=int)
    describe.add_argument("--match", help="procesa solo nombres o rutas que contengan este texto")
    describe.add_argument(
        "--cache", type=Path, help="JSONL anterior; reutiliza descripciones por content_hash"
    )
    describe.add_argument(
        "--timeout", type=float, default=120.0, help="segundos máximos por petición (120)"
    )

    ml_prepare = subparsers.add_parser("ml-prepare", help="vectoriza dataset y texto para el CVAE")
    ml_prepare.add_argument("dataset", type=Path)
    ml_prepare.add_argument("--profile", type=Path, required=True)
    ml_prepare.add_argument("--matrix", type=Path, required=True)
    ml_prepare.add_argument(
        "--skip-incomplete-captions",
        action="store_true",
        help="excluye del entrenamiento los registros que no sean sonic-v2",
    )
    ml_prepare.add_argument("--category", help="entrena solo una categoría, por ejemplo bass")

    ml_embed = subparsers.add_parser("ml-embed", help="calcula embeddings semánticos del texto")
    ml_embed.add_argument("dataset", type=Path)
    ml_embed.add_argument("--base-url", default="http://127.0.0.1:8081")
    ml_embed.add_argument("--model", required=True)
    ml_embed.add_argument("--output", "-o", type=Path, required=True)
    ml_embed.add_argument("--timeout", type=float, default=120.0)

    ml_resources = subparsers.add_parser(
        "ml-resources", help="crea catálogo de wavetables y LFO condicionado"
    )
    ml_resources.add_argument("dataset", type=Path)
    ml_resources.add_argument("--preset-root", type=Path, default=Path("data/raw"))
    ml_resources.add_argument("--output", "-o", type=Path, required=True)

    resource_train = subparsers.add_parser(
        "ml-resource-train", help="entrena el selector de wavetables y LFO"
    )
    resource_train.add_argument("catalog", type=Path)
    resource_train.add_argument("--checkpoint", type=Path, required=True)
    resource_train.add_argument("--epochs", type=int, default=200)
    resource_train.add_argument("--seed", type=int, default=42)

    ml_train = subparsers.add_parser("ml-train", help="entrena el CVAE condicionado")
    ml_train.add_argument("matrix", type=Path)
    ml_train.add_argument("--checkpoint", type=Path, required=True)
    ml_train.add_argument("--epochs", type=int, default=200)
    ml_train.add_argument("--seed", type=int, default=42)
    ml_train.add_argument("--latent-dim", type=int, default=64)
    ml_train.add_argument("--plot", type=Path, help="ruta SVG; por defecto junto al checkpoint")
    ml_train.add_argument("--kl-beta", type=float, default=0.01)
    ml_train.add_argument("--label-weight", type=float, default=0.1)
    ml_train.add_argument("--validation-fraction", type=float, default=0.15)
    ml_train.add_argument("--patience", type=int, default=50)
    ml_train.add_argument("--min-delta", type=float, default=1e-4)
    ml_train.add_argument("--condition-dropout", type=float, default=0.1)
    ml_train.add_argument("--semantic-weight", type=float, default=0.1)
    ml_train.add_argument("--free-bits", type=float, default=0.05)
    ml_train.add_argument("--active-unit-threshold", type=float, default=0.01)
    ml_train.add_argument("--latent-cycle-weight", type=float, default=0.05)
    ml_train.add_argument("--diversity-weight", type=float, default=0.5)
    ml_train.add_argument("--diversity-target", type=float, default=0.02)
    ml_train.add_argument("--active-unit-weight", type=float, default=1.0)
    ml_train.add_argument("--subtype-weight", type=float, default=0.5)
    ml_train.add_argument("--contrastive-weight", type=float, default=0.2)
    ml_train.add_argument("--semantic-temperature", type=float, default=0.07)
    ml_train.add_argument("--guidance-weight", type=float, default=0.1)
    ml_train.add_argument("--guidance-margin", type=float, default=0.2)

    generate = subparsers.add_parser("generate", help="genera presets nuevos desde texto")
    generate.add_argument("prompt")
    generate.add_argument("--checkpoint", type=Path, required=True)
    generate.add_argument("--profile", type=Path, required=True)
    generate.add_argument("--template-root", type=Path, default=Path("data/raw"))
    generate.add_argument("--output", "-o", type=Path, required=True)
    generate.add_argument("--count", type=int, default=1)
    generate.add_argument("--temperature", type=float, default=1.0)
    generate.add_argument("--embedding-base-url", default="http://127.0.0.1:8081")
    generate.add_argument("--embedding-model", required=True)
    generate.add_argument("--seed", type=int, help="seed reproducible para el muestreo latente")
    generate.add_argument("--guidance", type=float, default=1.0)
    generate.add_argument("--resources", type=Path, help="catálogo creado por ml-resources")
    generate.add_argument("--resource-selector", type=Path)

    validate = subparsers.add_parser("validate", help="valida un preset o un lote generado")
    validate.add_argument("path", type=Path)
    validate.add_argument("--profile", type=Path, required=True)
    validate.add_argument("--report", type=Path)

    benchmark = subparsers.add_parser("benchmark", help="genera y evalúa el benchmark bass fijo")
    benchmark.add_argument("--checkpoint", type=Path, required=True)
    benchmark.add_argument("--profile", type=Path, required=True)
    benchmark.add_argument("--template-root", type=Path, default=Path("data/raw"))
    benchmark.add_argument("--resources", type=Path, required=True)
    benchmark.add_argument("--resource-selector", type=Path, required=True)
    benchmark.add_argument("--output", "-o", type=Path, required=True)
    benchmark.add_argument("--embedding-base-url", default="http://127.0.0.1:8081")
    benchmark.add_argument("--embedding-model", required=True)
    benchmark.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    benchmark.add_argument("--guidance", type=float, default=1.25)
    benchmark.add_argument("--temperature", type=float, default=0.8)

    ml_split = subparsers.add_parser("ml-split", help="crea train/validation/test sin leakage")
    ml_split.add_argument("dataset", type=Path)
    ml_split.add_argument("--output-dir", type=Path, required=True)
    ml_split.add_argument("--seed", type=int, default=42)
    ml_split.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15))

    render_vital = subparsers.add_parser("render-vital", help="renderiza un plan con Vital VST3")
    render_vital.add_argument("plan", type=Path)
    render_vital.add_argument("--preset-root", type=Path, required=True)
    render_vital.add_argument("--plugin", type=Path, required=True)
    render_vital.add_argument("--report", type=Path)

    render_folder = subparsers.add_parser("render-folder", help="renderiza todos los .vital")
    render_folder.add_argument("root", type=Path)
    render_folder.add_argument("--audio-root", type=Path, required=True)
    render_folder.add_argument("--plugin", type=Path, required=True)
    render_folder.add_argument("--plan", type=Path, required=True)
    render_folder.add_argument("--report", type=Path, required=True)

    audio_report = subparsers.add_parser("audio-report", help="analiza una carpeta de WAV")
    audio_report.add_argument("root", type=Path)
    audio_report.add_argument("--output", "-o", type=Path, required=True)

    clap = subparsers.add_parser("clap-evaluate", help="evalúa correspondencia audio-texto")
    clap.add_argument("--audio-root", type=Path, required=True)
    clap.add_argument("--benchmark", type=Path, required=True)
    clap.add_argument("--model", default="laion/clap-htsat-unfused")
    clap.add_argument("--output", "-o", type=Path, required=True)

    listening = subparsers.add_parser("listening-pack", help="crea evaluación auditiva ciega")
    listening.add_argument("--audio-root", type=Path, required=True)
    listening.add_argument("--benchmark", type=Path, required=True)
    listening.add_argument("--output-dir", type=Path, required=True)
    listening.add_argument("--seed", type=int, default=42)
    listening.add_argument("--subtypes", nargs="+")
    listening.add_argument("--mode", choices=("standard", "strategy"), default="standard")

    listening_report = subparsers.add_parser(
        "listening-report", help="resume escucha humana y la contrasta con CLAP"
    )
    listening_report.add_argument("sheet", type=Path)
    listening_report.add_argument("--answer-key", type=Path, required=True)
    listening_report.add_argument("--clap-report", type=Path, required=True)
    listening_report.add_argument("--output", "-o", type=Path, required=True)

    rank = subparsers.add_parser("rank-candidates", help="ordena candidatos renderizados")
    rank.add_argument("--benchmark", type=Path, required=True)
    rank.add_argument("--audio-report", type=Path, required=True)
    rank.add_argument("--clap-report", type=Path, required=True)
    rank.add_argument("--output", "-o", type=Path, required=True)
    rank.add_argument("--top", type=int, default=3)

    compare = subparsers.add_parser("compare-baselines", help="crea comparación de generadores")
    compare.add_argument("--dataset", type=Path, required=True)
    compare.add_argument("--preset-root", type=Path, required=True)
    compare.add_argument("--checkpoint", type=Path, required=True)
    compare.add_argument("--profile", type=Path, required=True)
    compare.add_argument("--template-root", type=Path, default=Path("data/raw"))
    compare.add_argument("--resources", type=Path, required=True)
    compare.add_argument("--resource-selector", type=Path, required=True)
    compare.add_argument("--ranking", type=Path, required=True)
    compare.add_argument("--embedding-base-url", default="http://127.0.0.1:8081")
    compare.add_argument("--embedding-model", required=True)
    compare.add_argument("--output", "-o", type=Path, required=True)
    compare.add_argument("--seed", type=int, default=202)
    compare.add_argument("--guidance", type=float, default=1.0)

    caption_audit = subparsers.add_parser(
        "caption-audit-prepare", help="prepara una auditoría auditiva de captions"
    )
    caption_audit.add_argument("dataset", type=Path)
    caption_audit.add_argument("--preset-root", type=Path, required=True)
    caption_audit.add_argument("--audio-root", type=Path, required=True)
    caption_audit.add_argument("--output-dir", type=Path, required=True)
    caption_audit.add_argument("--per-subtype", type=int, default=3)
    caption_audit.add_argument("--seed", type=int, default=42)

    retrieve = subparsers.add_parser("retrieve-bases", help="recupera bases desde train")
    retrieve.add_argument("prompt")
    retrieve.add_argument(
        "--dataset", type=Path, default=Path("data/splits/bass-v1/train.jsonl")
    )
    retrieve.add_argument("--count", type=int, default=5)
    retrieve.add_argument("--embedding-base-url", default="http://127.0.0.1:8081")
    retrieve.add_argument("--embedding-model", required=True)
    retrieve.add_argument("--output", "-o", type=Path, required=True)

    mutate = subparsers.add_parser("mutate", help="genera mutaciones musicales controladas")
    mutate.add_argument("source", type=Path)
    mutate.add_argument("--profile", type=Path, required=True)
    mutate.add_argument("--output-dir", type=Path, required=True)
    mutate.add_argument("--intensity", choices=("soft", "medium", "strong"), default="medium")
    mutate.add_argument("--count", type=int, default=8)
    mutate.add_argument("--seed", type=int, default=42)

    novelty = subparsers.add_parser("novelty", help="mide novedad y selecciona diversidad")
    novelty.add_argument("source", type=Path)
    novelty.add_argument("candidates_root", type=Path)
    novelty.add_argument("--profile", type=Path, required=True)
    novelty.add_argument("--min-source-distance", type=float, default=0.0005)
    novelty.add_argument("--min-pairwise-distance", type=float, default=0.00025)
    novelty.add_argument("--top", type=int, default=8)
    novelty.add_argument("--output", "-o", type=Path, required=True)

    screen = subparsers.add_parser("screen-mutations", help="renderiza y filtra mutaciones")
    screen.add_argument("candidates_root", type=Path)
    screen.add_argument("--plugin", type=Path, required=True)
    screen.add_argument("--audio-root", type=Path, required=True)
    screen.add_argument("--novelty-report", type=Path, required=True)
    screen.add_argument("--top", type=int, default=8)
    screen.add_argument("--reuse-audio", action="store_true")
    screen.add_argument("--output", "-o", type=Path, required=True)

    strategy = subparsers.add_parser("strategy-pack", help="prepara comparación ciega final")
    strategy.add_argument("source", type=Path)
    strategy.add_argument("--mutation-report", type=Path, required=True)
    strategy.add_argument("--cvae-root", type=Path, required=True)
    strategy.add_argument("--prompt", required=True)
    strategy.add_argument("--per-strategy", type=int, default=3)
    strategy.add_argument("--output-dir", type=Path, required=True)

    structure_audit = subparsers.add_parser("structure-audit", help="audita topologías de Vital")
    structure_audit.add_argument("dataset", type=Path)
    structure_audit.add_argument("--split-dir", type=Path)
    structure_audit.add_argument("--markdown", type=Path)
    structure_audit.add_argument("--output", "-o", type=Path, required=True)

    hierarchical = subparsers.add_parser(
        "hierarchical-export", help="exporta los splits en bloques reversibles de Vital"
    )
    hierarchical.add_argument("--split-dir", type=Path, required=True)
    hierarchical.add_argument("--preset-root", type=Path, default=Path("data/raw"))
    hierarchical.add_argument("--output-dir", type=Path, required=True)

    audio_corpus = subparsers.add_parser(
        "audio-corpus", help="renderiza y analiza el corpus jerárquico sin CLAP"
    )
    audio_corpus.add_argument("--hierarchical-dir", type=Path, required=True)
    audio_corpus.add_argument("--preset-root", type=Path, default=Path("data/raw"))
    audio_corpus.add_argument("--plugin", type=Path, required=True)
    audio_corpus.add_argument("--audio-root", type=Path, required=True)
    audio_corpus.add_argument("--output-dir", type=Path, required=True)
    audio_corpus.add_argument("--reuse-audio", action="store_true")
    audio_corpus.add_argument("--sample-rate", type=int, default=48000)
    audio_corpus.add_argument("--target-peak-dbfs", type=float, default=-1.0)

    oracle_train = subparsers.add_parser(
        "oracle-train", help="entrena las cabezas de bloques con estructura real"
    )
    oracle_train.add_argument("--train", type=Path, required=True)
    oracle_train.add_argument("--validation", type=Path, required=True)
    oracle_train.add_argument("--checkpoint", type=Path, required=True)
    oracle_train.add_argument("--epochs", type=int, default=200)
    oracle_train.add_argument("--seed", type=int, default=42)

    oracle_run = subparsers.add_parser(
        "oracle-experiment", help="sustituye bloques progresivamente y renderiza"
    )
    oracle_run.add_argument("--checkpoint", type=Path, required=True)
    oracle_run.add_argument("--validation", type=Path, required=True)
    oracle_run.add_argument("--plugin", type=Path, required=True)
    oracle_run.add_argument("--output-dir", type=Path, required=True)
    oracle_run.add_argument("--count", type=int, default=20)
    oracle_run.add_argument("--seed", type=int, default=42)
    oracle_run.add_argument("--sample-rate", type=int, default=48000)
    oracle_run.add_argument("--target-peak-dbfs", type=float, default=-1.0)

    oracle_listening = subparsers.add_parser(
        "oracle-listening-pack", help="crea la evaluación ciega del experimento oracle"
    )
    oracle_listening.add_argument("--results", type=Path, required=True)
    oracle_listening.add_argument("--corpus-dir", type=Path, required=True)
    oracle_listening.add_argument("--output-dir", type=Path, required=True)
    oracle_listening.add_argument("--seed", type=int, default=2027)
    oracle_listening.add_argument("--batch-size", type=int, default=20)

    oracle_report = subparsers.add_parser(
        "oracle-listening-report", help="calcula la decisión absoluta tras la escucha"
    )
    oracle_report.add_argument("pack_dir", type=Path)
    oracle_report.add_argument("--output", "-o", type=Path, required=True)

    assisted = subparsers.add_parser(
        "assisted-generate", help="genera desde prompt conservando los bloques oracle estables"
    )
    assisted.add_argument("base_preset", type=Path, nargs="?")
    assisted.add_argument("--prompt", required=True)
    assisted.add_argument("--checkpoint", type=Path, required=True)
    assisted.add_argument("--output", "-o", type=Path, required=True)
    assisted.add_argument("--embedding-base-url", default="http://127.0.0.1:8081")
    assisted.add_argument("--embedding-model", required=True)
    assisted.add_argument("--timeout", type=float, default=120.0)
    assisted.add_argument("--base-root", type=Path, default=Path("data/raw"))
    assisted.add_argument("--seed", type=int)
    assisted.add_argument("--count", type=int, default=1)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "scan":
        if not args.root.is_dir():
            raise SystemExit(f"No existe la carpeta: {args.root}")
        records, errors = scan(args.root, load_sources(args.sources))
        write_jsonl(records, args.output)
        if args.errors:
            args.errors.parent.mkdir(parents=True, exist_ok=True)
            args.errors.write_text(
                json.dumps(errors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        duplicates = sum(bool(record["duplicate_content"]) for record in records)
        allowed = sum(bool(record["provenance"].get("training_allowed")) for record in records)
        print(
            f"{len(records)} presets válidos; {len(errors)} errores; "
            f"{duplicates} duplicados; {allowed} autorizados para entrenamiento."
        )
        return 0
    if args.command == "render-plan":
        plan = build_render_plan(read_jsonl(args.dataset), args.audio_root)
        write_render_plan(plan, args.output)
        print(f"Plan creado para {len(plan)} presets: {args.output}")
        return 0
    if args.command == "analyze-audio":
        records, errors = enrich_audio(read_jsonl(args.dataset), args.audio_root)
        write_jsonl(records, args.output)
        if args.errors:
            args.errors.parent.mkdir(parents=True, exist_ok=True)
            args.errors.write_text(
                json.dumps(errors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        analyzed = sum(record.get("audio_features") is not None for record in records)
        print(f"{analyzed}/{len(records)} WAV analizados; {len(errors)} errores.")
        return 0
    if args.command == "describe":
        cache_records = read_jsonl(args.cache) if args.cache else []
        if args.output.exists() and args.output != args.cache:
            cache_records.extend(read_jsonl(args.output))

        def checkpoint(
            current_records: list[dict[str, object]], current_errors: list[dict[str, str]]
        ) -> None:
            write_jsonl(current_records, args.output)
            if args.errors:
                args.errors.parent.mkdir(parents=True, exist_ok=True)
                args.errors.write_text(
                    json.dumps(current_errors, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )

        records, errors = describe_dataset(
            read_jsonl(args.dataset),
            base_url=args.base_url,
            model=args.model,
            limit=args.limit,
            match=args.match,
            cache_records=cache_records,
            timeout=args.timeout,
            on_progress=checkpoint,
        )
        write_jsonl(records, args.output)
        if args.errors:
            args.errors.parent.mkdir(parents=True, exist_ok=True)
            args.errors.write_text(
                json.dumps(errors, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        described = sum(
            str(record.get("description_source", "")).startswith("local_llm:") for record in records
        )
        print(f"{described}/{len(records)} descriptions generated; {len(errors)} errors.")
        return 0
    if args.command == "ml-prepare":
        summary = prepare(
            args.dataset,
            args.profile,
            args.matrix,
            skip_incomplete_captions=args.skip_incomplete_captions,
            category=args.category,
        )
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "ml-embed":
        records = read_jsonl(args.dataset)
        previous = read_jsonl(args.output) if args.output.exists() else []
        cache = embedding_cache(previous, args.model)
        source = f"embedding:{args.model}"
        for index, record in enumerate(records, start=1):
            key = str(record.get("content_hash", ""))
            vector = cache.get(key)
            status = "cached" if vector is not None else "embedded"
            if vector is None:
                vector = embed_text(
                    str(record.get("description", "")),
                    base_url=args.base_url,
                    model=args.model,
                    timeout=args.timeout,
                )
            record["text_embedding"] = vector
            record["embedding_source"] = source
            write_jsonl(records, args.output)
            print(f"[{index}/{len(records)}] {status}: {record.get('preset_name', '')}")
        print(f"{len(records)} semantic embeddings written to {args.output}")
        return 0
    if args.command == "ml-resources":
        summary = build_resource_catalog(args.dataset, args.preset_root, args.output)
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "ml-resource-train":
        train_resource_selector(
            args.catalog, args.checkpoint, epochs=args.epochs, seed=args.seed
        )
        return 0
    if args.command == "ml-train":
        from .ml_train import train

        train(
            args.matrix,
            args.checkpoint,
            epochs=args.epochs,
            seed=args.seed,
            latent_dim=args.latent_dim,
            plot=args.plot,
            kl_beta=args.kl_beta,
            label_weight=args.label_weight,
            validation_fraction=args.validation_fraction,
            patience=args.patience,
            min_delta=args.min_delta,
            condition_dropout=args.condition_dropout,
            semantic_weight=args.semantic_weight,
            free_bits=args.free_bits,
            active_unit_threshold=args.active_unit_threshold,
            latent_cycle_weight=args.latent_cycle_weight,
            diversity_weight=args.diversity_weight,
            diversity_target=args.diversity_target,
            active_unit_weight=args.active_unit_weight,
            subtype_weight=args.subtype_weight,
            contrastive_weight=args.contrastive_weight,
            semantic_temperature=args.semantic_temperature,
            guidance_weight=args.guidance_weight,
            guidance_margin=args.guidance_margin,
        )
        return 0
    if args.command == "generate":
        from .ml_generate import generate

        outputs = generate(
            args.prompt,
            args.checkpoint,
            args.profile,
            args.template_root,
            args.output,
            count=args.count,
            temperature=args.temperature,
            embedding_base_url=args.embedding_base_url,
            embedding_model=args.embedding_model,
            seed=args.seed,
            guidance=args.guidance,
            resources=args.resources,
            resource_selector=args.resource_selector,
        )
        for path in outputs:
            print(path)
        return 0
    if args.command == "validate":
        from .validation import validate_batch

        report = validate_batch(args.path, args.profile, args.report)
        print(json.dumps({key: report[key] for key in ("files", "valid", "invalid")}, indent=2))
        return 1 if report["invalid"] else 0
    if args.command == "benchmark":
        from .benchmark import run_benchmark

        report = run_benchmark(
            checkpoint=args.checkpoint,
            profile=args.profile,
            template_root=args.template_root,
            resources=args.resources,
            resource_selector=args.resource_selector,
            output=args.output,
            embedding_base_url=args.embedding_base_url,
            embedding_model=args.embedding_model,
            seeds=args.seeds,
            guidance=args.guidance,
            temperature=args.temperature,
        )
        print(json.dumps({key: report[key] for key in ("generated", "validation")}, indent=2))
        return 1 if report["validation"]["invalid"] else 0
    if args.command == "ml-split":
        from .splits import create_split

        manifest = create_split(
            args.dataset, args.output_dir, seed=args.seed, ratios=tuple(args.ratios)
        )
        print(json.dumps(manifest, indent=2))
        return 0
    if args.command == "render-vital":
        from .vst_render import render_plan

        results = render_plan(args.plan, args.preset_root, args.plugin)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        return 0
    if args.command == "render-folder":
        from .vst_render import render_plan

        plan = build_folder_render_plan(args.root, args.audio_root)
        write_render_plan(plan, args.plan)
        results = render_plan(args.plan, args.root, args.plugin)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        return 0
    if args.command == "audio-report":
        from .vst_render import analyze_audio_folder

        report = analyze_audio_folder(args.root, args.output)
        print(
            json.dumps(
                {key: report[key] for key in ("files", "analyzed", "silent", "clipped")},
                indent=2,
            )
        )
        return 1 if report["errors"] else 0
    if args.command == "clap-evaluate":
        from .audio_text import evaluate_clap

        report = evaluate_clap(
            args.audio_root, args.benchmark, args.output, model_name=args.model
        )
        print(
            json.dumps(
                {key: report[key] for key in ("top1_accuracy", "mean_margin", "positive_margins")},
                indent=2,
            )
        )
        return 0
    if args.command == "listening-pack":
        from .listening import create_blind_listening_pack

        report = create_blind_listening_pack(
            args.audio_root,
            args.benchmark,
            args.output_dir,
            seed=args.seed,
            subtypes=set(args.subtypes) if args.subtypes else None,
            mode=args.mode,
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "listening-report":
        from .listening import summarize_listening

        report = summarize_listening(
            args.sheet, args.answer_key, args.clap_report, args.output
        )
        keys = (
            "samples",
            "audible",
            "silent",
            "mean_bass",
            "mean_quality",
            "mean_prompt_match",
            "human_subtype_accuracy",
            "clap_subtype_accuracy",
            "human_clap_prediction_agreement",
        )
        print(json.dumps({key: report[key] for key in keys}, indent=2))
        return 0
    if args.command == "rank-candidates":
        from .candidate_rank import rank_candidates

        report = rank_candidates(
            args.benchmark,
            args.audio_report,
            args.clap_report,
            args.output,
            top=args.top,
        )
        print(
            json.dumps(
                {key: report[key] for key in ("generated", "eligible", "rejected")},
                indent=2,
            )
        )
        return 0
    if args.command == "compare-baselines":
        from .baselines import build_baseline_comparison

        report = build_baseline_comparison(
            dataset=args.dataset,
            preset_root=args.preset_root,
            checkpoint=args.checkpoint,
            profile_path=args.profile,
            template_root=args.template_root,
            resources=args.resources,
            resource_selector=args.resource_selector,
            ranking_path=args.ranking,
            output=args.output,
            embedding_base_url=args.embedding_base_url,
            embedding_model=args.embedding_model,
            seed=args.seed,
            guidance=args.guidance,
        )
        print(json.dumps({key: report[key] for key in ("generated", "validation")}, indent=2))
        return 0
    if args.command == "caption-audit-prepare":
        from .caption_audit import prepare_caption_audit

        report = prepare_caption_audit(
            args.dataset,
            args.preset_root,
            args.output_dir,
            args.audio_root,
            per_subtype=args.per_subtype,
            seed=args.seed,
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "retrieve-bases":
        from .retrieval import retrieve_bases

        report = retrieve_bases(
            args.prompt,
            args.dataset,
            args.output,
            count=args.count,
            embedding_base_url=args.embedding_base_url,
            embedding_model=args.embedding_model,
        )
        print(
            json.dumps(
                {
                    "returned": report["returned"],
                    "results": [
                        {
                            key: item[key]
                            for key in ("rank", "preset_name", "subtypes", "semantic_similarity")
                        }
                        for item in report["results"]
                    ],
                },
                indent=2,
            )
        )
        return 0
    if args.command == "mutate":
        from .mutation import generate_mutations

        report = generate_mutations(
            args.source,
            args.profile,
            args.output_dir,
            intensity=args.intensity,
            count=args.count,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "count": report["count"],
                    "intensity": report["intensity"],
                    "changes": [len(item["changes"]) for item in report["variants"]],
                },
                indent=2,
            )
        )
        return 0
    if args.command == "novelty":
        from .novelty import analyze_novelty

        report = analyze_novelty(
            args.source,
            args.candidates_root,
            args.profile,
            args.output,
            min_source_distance=args.min_source_distance,
            min_pairwise_distance=args.min_pairwise_distance,
            top=args.top,
        )
        print(
            json.dumps(
                {
                    key: report[key] for key in ("analyzed", "eligible", "selected")
                },
                indent=2,
            )
        )
        return 0
    if args.command == "screen-mutations":
        from .audio_selection import render_and_select

        report = render_and_select(
            args.candidates_root,
            args.plugin,
            args.audio_root,
            args.novelty_report,
            args.output,
            top=args.top,
            reuse_audio=args.reuse_audio,
        )
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in ("analyzed", "eligible", "rejected", "selected")
                },
                indent=2,
            )
        )
        return 0
    if args.command == "strategy-pack":
        from .strategy_evaluation import prepare_strategy_comparison

        report = prepare_strategy_comparison(
            args.source,
            args.mutation_report,
            args.cvae_root,
            args.output_dir,
            prompt=args.prompt,
            per_strategy=args.per_strategy,
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "structure-audit":
        from .structure_audit import audit_structures

        report = audit_structures(
            args.dataset,
            args.output,
            markdown=args.markdown,
            split_dir=args.split_dir,
        )
        print(
            json.dumps(
                {
                    key: report[key]
                    for key in (
                        "presets",
                        "unique_parameter_hashes",
                        "unique_structures",
                        "unique_resource_sets",
                    )
                },
                indent=2,
            )
        )
        return 0
    if args.command == "hierarchical-export":
        from .hierarchical_dataset import export_hierarchical_dataset

        report = export_hierarchical_dataset(
            args.split_dir,
            args.preset_root,
            args.output_dir,
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "audio-corpus":
        from .audio_corpus import build_audio_corpus

        report = build_audio_corpus(
            args.hierarchical_dir,
            args.preset_root,
            args.plugin,
            args.audio_root,
            args.output_dir,
            reuse_audio=args.reuse_audio,
            sample_rate=args.sample_rate,
            target_peak_dbfs=args.target_peak_dbfs,
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "oracle-train":
        from .oracle_model import train_oracle_model

        report = train_oracle_model(
            args.train,
            args.validation,
            args.checkpoint,
            epochs=args.epochs,
            seed=args.seed,
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "oracle-experiment":
        from .oracle_experiment import run_oracle_experiment

        report = run_oracle_experiment(
            args.checkpoint,
            args.validation,
            args.plugin,
            args.output_dir,
            count=args.count,
            seed=args.seed,
            sample_rate=args.sample_rate,
            target_peak_dbfs=args.target_peak_dbfs,
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "oracle-listening-pack":
        from .oracle_listening import prepare_oracle_listening

        report = prepare_oracle_listening(
            args.results,
            args.corpus_dir,
            args.output_dir,
            seed=args.seed,
            batch_size=args.batch_size,
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.command == "oracle-listening-report":
        from .oracle_listening import score_oracle_listening

        report = score_oracle_listening(args.pack_dir, args.output)
        print(json.dumps({key: report[key] for key in ("scored", "required", "complete")}, indent=2))
        return 0
    if args.command == "assisted-generate":
        from .assisted_generate import (
            choose_random_base,
            choose_random_bases,
            generate_assisted,
            generate_assisted_batch,
        )

        if args.count < 1:
            raise SystemExit("--count debe ser al menos 1")
        if not args.checkpoint.is_file():
            raise SystemExit(f"No existe el checkpoint: {args.checkpoint}")
        base_preset = args.base_preset
        if base_preset is not None and args.count > 1:
            raise SystemExit(
                "Para generar varios presets no indiques una base fija; "
                "se elegirán bases aleatorias distintas."
            )
        if args.count > 1:
            if args.output.suffix:
                raise SystemExit("Con --count mayor que 1, --output debe ser una carpeta")
            try:
                bases = choose_random_bases(args.base_root, count=args.count, seed=args.seed)
            except (FileNotFoundError, ValueError) as exc:
                raise SystemExit(str(exc)) from exc
            print(f"Bases aleatorias: {len(bases)}")
            reports = generate_assisted_batch(
                bases,
                args.prompt,
                args.checkpoint,
                args.output,
                embedding_base_url=args.embedding_base_url,
                embedding_model=args.embedding_model,
                timeout=args.timeout,
            )
            print(json.dumps({"count": len(reports), "outputs": reports}, indent=2))
            return 0
        if base_preset is None:
            try:
                base_preset = choose_random_base(args.base_root, seed=args.seed)
            except FileNotFoundError as exc:
                raise SystemExit(str(exc)) from exc
            print(f"Base aleatoria: {base_preset}")
        if not base_preset.is_file():
            raise SystemExit(
                f"No existe el preset base: {base_preset}. "
                "Sustituye la ruta de ejemplo por un archivo .vital real."
            )
        report = generate_assisted(
            base_preset,
            args.prompt,
            args.checkpoint,
            args.output,
            embedding_base_url=args.embedding_base_url,
            embedding_model=args.embedding_model,
            timeout=args.timeout,
        )
        print(json.dumps(report, indent=2))
        return 0
    return 2
