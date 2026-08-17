from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from fallout_localizer.archives.dat import open_dat
from fallout_localizer.corpus.text import build_text_corpus
from fallout_localizer.formats.msg import load_msg, save_msg
from fallout_localizer.localization.dataset import (
    build_localization_dataset,
    dataset_summary_payload,
    localization_unit_payload,
)
from fallout_localizer.localization.memory import (
    TranslationMemoryScope,
    build_exact_translation_memory,
    exact_match_group_payload,
    translation_memory_analysis,
)
from fallout_localizer.localization.classification import (
    classify_dataset,
    semantic_annotation_payload,
    semantic_summary_payload,
)
from fallout_localizer.scanner.game import (
    ResourceKind,
    resolve_path,
    scan_installation,
)


def cmd_parse(args: argparse.Namespace) -> int:
    document = load_msg(
        args.input,
        encoding=args.encoding,
        strict_duplicates=not args.allow_duplicate_ids,
    )
    payload = [
        {"id": entry.message_id, "sound": entry.sound, "text": entry.text}
        for entry in document.entries
    ]
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_roundtrip(args: argparse.Namespace) -> int:
    document = load_msg(
        args.input,
        encoding=args.encoding,
        strict_duplicates=not args.allow_duplicate_ids,
    )
    save_msg(document, args.output)
    return 0


def cmd_dat_list(args: argparse.Namespace) -> int:
    archive = open_dat(args.input, format=args.format)
    payload = {
        "archive": str(archive.path),
        "format": archive.format.value,
        "files": [
            {
                "path": entry.normalized_path,
                "compressed": entry.compressed,
                "size": entry.unpacked_size,
                "packed_size": entry.packed_size,
                "offset": entry.offset,
            }
            for entry in archive.entries
        ],
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print(f"{archive.path} [{archive.format.value}] {len(archive.entries)} files")
        for entry in archive.entries:
            flag = "C" if entry.compressed else "-"
            print(
                f"{flag} {entry.unpacked_size:>10} {entry.packed_size:>10} "
                f"{entry.offset:>10}  {entry.normalized_path}"
            )
    return 0


def cmd_dat_extract(args: argparse.Namespace) -> int:
    archive = open_dat(args.input, format=args.format)
    data = archive.read(args.virtual_path)
    output = Path(args.output)
    if output.exists() and not args.force:
        raise SystemExit(f"refusing to overwrite existing file: {output} (use --force)")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    print(f"Extracted {len(data)} bytes -> {output}")
    return 0


def _resolved_payload(resource):
    shadowed = []
    for index, candidate in enumerate(resource.shadowed):
        item = {
            "kind": candidate.kind.value,
            "source": candidate.source_name,
            "size": candidate.size,
            "priority": candidate.priority,
        }
        if index < len(resource.shadowed_sha256):
            item["sha256"] = resource.shadowed_sha256[index]
        shadowed.append(item)

    selected = {
        "kind": resource.selected.kind.value,
        "source": resource.selected.source_name,
        "size": resource.selected.size,
        "priority": resource.selected.priority,
    }
    if resource.selected_sha256:
        selected["sha256"] = resource.selected_sha256

    return {
        "virtual_path": resource.virtual_path,
        "relation": resource.relation.value,
        "selected": selected,
        "shadowed": shadowed,
    }


def cmd_scan(args: argparse.Namespace) -> int:
    result = scan_installation(args.root)
    effective = result.resolve(hashes=False)
    extensions = Counter(
        Path(resource.virtual_path).suffix.lower() or "<none>"
        for resource in effective
    )
    effective_msg = [
        resource
        for resource in effective
        if resource.virtual_path.casefold().endswith(".msg")
    ]
    collisions = [resource for resource in effective if resource.shadowed]

    payload = {
        "root": str(result.root),
        "config": str(result.layout.config_path) if result.layout.config_path else None,
        "archives": [
            {"path": str(archive.path), "format": archive.format.value, "files": len(archive.entries)}
            for archive in result.archives
        ],
        "patch_directories": [str(path) for path in result.layout.patch_paths],
        "candidate_count": len(result.resources),
        "effective_resource_count": len(effective),
        "shadowed_path_count": len(collisions),
        "candidate_msg_count": len(result.msg_files()),
        "effective_msg_count": len(effective_msg),
        "extensions": dict(extensions.most_common()),
        "errors": result.errors,
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"Root:                {result.root}")
    print(f"Config:              {result.layout.config_path or '<defaults>'}")
    print(f"Archives:            {len(result.archives)}")
    for archive in result.archives:
        print(f"  - {archive.path.name}: {archive.format.value}, {len(archive.entries)} files")
    print("Patch directories:")
    for patch in result.layout.patch_paths:
        print(f"  - {patch}")
    print(f"Resource candidates: {len(result.resources)}")
    print(f"Effective resources: {len(effective)}")
    print(f"Shadowed paths:      {len(collisions)}")
    print(f"MSG candidates:      {len(result.msg_files())}")
    print(f"Effective MSG files: {len(effective_msg)}")
    if result.errors:
        print("Errors:")
        for error in result.errors:
            print(f"  - {error}")
    return 0


def cmd_resolve(args: argparse.Namespace) -> int:
    result = scan_installation(args.root)
    resource = resolve_path(result, args.virtual_path, hashes=not args.no_hash)
    payload = _resolved_payload(resource)

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(resource.virtual_path)
    print(f"Relation: {resource.relation.value.upper()}")
    print("Effective:")
    print(f"  [{resource.selected.kind.value}] {resource.selected.source_name}")
    print(f"  size={resource.selected.size} priority={resource.selected.priority}")
    if resource.selected_sha256:
        print(f"  sha256={resource.selected_sha256}")

    if resource.shadowed:
        print("Shadowed:")
        for index, candidate in enumerate(resource.shadowed):
            print(f"  [{candidate.kind.value}] {candidate.source_name}")
            print(f"  size={candidate.size} priority={candidate.priority}")
            if index < len(resource.shadowed_sha256):
                print(f"  sha256={resource.shadowed_sha256[index]}")
    else:
        print("Shadowed: none")
    return 0


def cmd_overrides(args: argparse.Namespace) -> int:
    result = scan_installation(args.root)
    effective = result.resolve(hashes=True)
    if args.extension:
        suffix = args.extension.casefold()
        effective = [item for item in effective if item.virtual_path.casefold().endswith(suffix)]

    # Show paths where a patch candidate either shadows something or introduces
    # a new resource. Base DAT-only resources are intentionally omitted.
    rows = [
        item
        for item in effective
        if item.shadowed or item.selected.kind is ResourceKind.LOOSE
    ]

    if args.json:
        print(json.dumps([_resolved_payload(item) for item in rows], ensure_ascii=False, indent=2))
        return 0

    for item in rows:
        print(
            f"{item.relation.value.upper():<10} "
            f"{item.selected.size:>10}  {item.virtual_path}"
        )
    print(f"Total: {len(rows)}")
    return 0



def _corpus_file_payload(item):
    return {
        "virtual_path": item.virtual_path,
        "language": item.language,
        "domain": item.domain,
        "filename": item.filename,
        "source_kind": item.source_kind,
        "source": item.source,
        "relation": item.relation.value,
        "size": item.size,
        "sha256": item.sha256,
        "parse_status": item.parse_status.value,
        "encoding": item.encoding,
        "entry_count": item.entry_count,
        "raw_line_count": item.raw_line_count,
        "empty_entry_count": item.empty_entry_count,
        "voiced_entry_count": item.voiced_entry_count,
        "word_count": item.word_count,
        "character_count": item.character_count,
        "duplicate_ids": item.duplicate_ids,
        "error": item.error,
    }


def _corpus_payload(corpus, *, language=None, domain=None):
    groups = defaultdict(lambda: {
        "files": 0,
        "entries": 0,
        "words": 0,
        "characters": 0,
        "bytes": 0,
        "parse_errors": 0,
    })
    for item in corpus.files:
        key = (item.language or "<UNCLASSIFIED>", item.domain or "<UNCLASSIFIED>")
        group = groups[key]
        group["files"] += 1
        group["entries"] += item.entry_count
        group["words"] += item.word_count
        group["characters"] += item.character_count
        group["bytes"] += item.size
        if item.parse_status.value not in ("ok", "unclassified"):
            group["parse_errors"] += 1

    group_rows = [
        {"language": lang, "domain": dom, **values}
        for (lang, dom), values in sorted(groups.items())
    ]
    return {
        "schema": "fallout-localizer-corpus-manifest-v1",
        "root": str(corpus.root),
        "selection": {
            "language": language.upper() if language else None,
            "domain": domain.upper() if domain else None,
            "encoding": corpus.encoding,
        },
        "fingerprint_sha256": corpus.fingerprint,
        "summary": {
            "files": len(corpus.files),
            "parsed_files": len(corpus.parsed_files),
            "entries": corpus.total_entries,
            "unique_texts": corpus.unique_text_count,
            "words": corpus.total_words,
            "characters": corpus.total_characters,
            "bytes": corpus.total_bytes,
            "parse_status": dict(corpus.parse_status_counts()),
            "groups": group_rows,
            "scan_errors": corpus.scan_errors,
        },
        "files": [_corpus_file_payload(item) for item in corpus.files],
    }


def cmd_corpus(args: argparse.Namespace) -> int:
    scan = scan_installation(args.root)
    corpus = build_text_corpus(
        scan,
        language=args.language,
        domain=args.domain,
        encoding=args.encoding,
        include_unclassified=args.include_unclassified,
    )
    payload = _corpus_payload(corpus, language=args.language, domain=args.domain)

    if args.manifest:
        output = Path(args.manifest)
        if output.exists() and not args.force:
            raise SystemExit(
                f"refusing to overwrite existing manifest: {output} (use --force)"
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    selection = []
    if args.language:
        selection.append(f"language={args.language.upper()}")
    if args.domain:
        selection.append(f"domain={args.domain.upper()}")
    selection_text = ", ".join(selection) if selection else "all classified MSG"

    print("Fallout Text Corpus")
    print(f"Root:        {corpus.root}")
    print(f"Selection:   {selection_text}")
    print(f"Encoding:    {corpus.encoding}")
    print(f"Fingerprint: {corpus.fingerprint}")
    print()
    print(f"{'Language':<14} {'Domain':<12} {'Files':>7} {'Entries':>9} {'Words':>10} {'Errors':>7}")
    print("-" * 65)
    for group in payload["summary"]["groups"]:
        print(
            f"{group['language']:<14} {group['domain']:<12} "
            f"{group['files']:>7} {group['entries']:>9} "
            f"{group['words']:>10} {group['parse_errors']:>7}"
        )
    print("-" * 65)
    print(f"Files:        {len(corpus.files)}")
    print(f"Parsed files: {len(corpus.parsed_files)}")
    print(f"Entries:      {corpus.total_entries}")
    print(f"Unique texts: {corpus.unique_text_count}")
    print(f"Words:        {corpus.total_words}")
    print(f"Characters:   {corpus.total_characters}")
    print(f"Bytes:        {corpus.total_bytes}")
    statuses = ", ".join(
        f"{key}={value}" for key, value in sorted(corpus.parse_status_counts().items())
    )
    print(f"Parse status: {statuses or '<none>'}")
    if args.manifest:
        print(f"Manifest:     {Path(args.manifest)}")
    if corpus.scan_errors:
        print("Scan errors:")
        for error in corpus.scan_errors:
            print(f"  - {error}")
    return 0


def cmd_dataset(args: argparse.Namespace) -> int:
    scan = scan_installation(args.root)
    dataset = build_localization_dataset(
        scan,
        language=args.language,
        domain=args.domain,
        encoding=args.encoding,
    )
    summary = dataset_summary_payload(dataset)

    if args.output:
        output = Path(args.output)
        if output.exists() and not args.force:
            raise SystemExit(
                f"refusing to overwrite existing dataset: {output} (use --force)"
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="\n") as stream:
            for unit in dataset.units:
                stream.write(
                    json.dumps(
                        localization_unit_payload(unit),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
                stream.write("\n")

    if args.summary:
        summary_output = Path(args.summary)
        if summary_output.exists() and not args.force:
            raise SystemExit(
                f"refusing to overwrite existing summary: {summary_output} (use --force)"
            )
        summary_output.parent.mkdir(parents=True, exist_ok=True)
        summary_output.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    selection = []
    if dataset.language:
        selection.append(f"language={dataset.language}")
    if dataset.domain:
        selection.append(f"domain={dataset.domain}")
    selection_text = ", ".join(selection) if selection else "all classified MSG"

    print("Fallout Localization Dataset")
    print(f"Root:               {dataset.root}")
    print(f"Selection:          {selection_text}")
    print(f"Encoding:           {dataset.encoding}")
    print(f"Corpus fingerprint: {dataset.corpus_fingerprint}")
    print(f"Dataset fingerprint:{dataset.fingerprint}")
    print()
    print(
        f"{'Domain':<12} {'Units':>9} {'Non-empty':>11} "
        f"{'Unique':>9} {'Reusable':>10} {'Reuse %':>9} {'Words':>10}"
    )
    print("-" * 77)
    for group in summary["summary"]["groups"]:
        print(
            f"{group['domain']:<12} {group['units']:>9} "
            f"{group['non_empty_units']:>11} "
            f"{group['unique_non_empty_texts']:>9} "
            f"{group['exact_match_reusable_occurrences']:>10} "
            f"{group['exact_match_reuse_ratio'] * 100:>8.2f}% "
            f"{group['words']:>10}"
        )
    print("-" * 77)
    print(f"Files:               {dataset.files}")
    print(f"Units:               {dataset.total_units}")
    print(f"Non-empty units:     {dataset.non_empty_units}")
    print(f"Empty units:         {dataset.empty_units}")
    print(f"Unique non-empty:    {dataset.unique_non_empty_texts}")
    print(f"Reusable exact-match:{dataset.exact_match_reusable_occurrences}")
    print(f"Upper-bound reuse:   {dataset.exact_match_reuse_ratio * 100:.2f}%")
    print(f"Words:               {dataset.total_words}")
    print(f"Characters:          {dataset.total_characters}")
    if args.output:
        print(f"JSONL dataset:       {Path(args.output)}")
    if args.summary:
        print(f"Summary:             {Path(args.summary)}")
    if dataset.scan_errors:
        print("Scan errors:")
        for error in dataset.scan_errors:
            print(f"  - {error}")
    return 0


def _preview_text(text: str, limit: int = 80) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: max(0, limit - 1)] + "…"


def cmd_tm_analyze(args: argparse.Namespace) -> int:
    scan = scan_installation(args.root)
    dataset = build_localization_dataset(
        scan,
        language=args.language,
        domain=args.domain,
        encoding=args.encoding,
    )
    analysis = translation_memory_analysis(dataset)
    scope = TranslationMemoryScope(args.scope)
    index = build_exact_translation_memory(dataset, scope=scope)
    repeated = [
        group for group in index.repeated_groups
        if group.occurrences >= args.min_count
    ]

    if args.output:
        output = Path(args.output)
        if output.exists() and not args.force:
            raise SystemExit(
                f"refusing to overwrite existing TM analysis: {output} (use --force)"
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="\n") as stream:
            for group in repeated:
                stream.write(
                    json.dumps(
                        exact_match_group_payload(group),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
                stream.write("\n")

    payload = {
        **analysis,
        "listing": {
            "scope": scope.value,
            "min_count": args.min_count,
            "groups": [exact_match_group_payload(group) for group in repeated],
        },
    }

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    d = analysis["domain_scoped"]
    g = analysis["global"]
    x = analysis["cross_domain"]
    print("Exact-Match Translation Memory Analysis")
    print(f"Dataset fingerprint:       {dataset.fingerprint}")
    print(f"Non-empty units:           {dataset.non_empty_units}")
    print()
    print("Reuse baseline")
    print(
        f"  Domain-scoped keys:      {d['keys']}"
    )
    print(
        f"  Domain-scoped reusable:  {d['reusable_occurrences']} "
        f"({d['reuse_ratio'] * 100:.2f}%)"
    )
    print(
        f"  Global keys:             {g['keys']}"
    )
    print(
        f"  Global reusable:         {g['reusable_occurrences']} "
        f"({g['reuse_ratio'] * 100:.2f}%)"
    )
    print(
        f"  Cross-domain texts:      {x['shared_texts']}"
    )
    print(
        f"  Cross-domain extra reuse:{x['incremental_reusable_occurrences']} "
        f"({x['incremental_reuse_ratio'] * 100:.2f}%)"
    )
    print()
    print("Policy (domain-scoped repeated occurrences)")
    policies = d["policy_reusable_occurrences"]
    print(
        f"  GAME exact candidates:   "
        f"{policies.get('game_exact_candidate', 0)}"
    )
    print(
        f"  DIALOG context required: "
        f"{policies.get('dialog_context_required', 0)}"
    )
    print()
    print(
        f"Top repeated groups [{scope.value}], min_count={args.min_count}, "
        f"showing {min(args.top, len(repeated))}/{len(repeated)}"
    )
    print(
        f"{'Count':>7} {'Domain(s)':<17} {'Policy':<25} Text"
    )
    print("-" * 100)
    for group in repeated[: args.top]:
        print(
            f"{group.occurrences:>7} "
            f"{','.join(group.domains):<17} "
            f"{group.policy.value:<25} "
            f"{_preview_text(group.source_text)}"
        )
    if args.output:
        print(f"TM groups JSONL:           {Path(args.output)}")
    return 0


def cmd_semantic_analyze(args: argparse.Namespace) -> int:
    scan = scan_installation(args.root)
    dataset = build_localization_dataset(
        scan,
        language=args.language,
        domain=args.domain,
        encoding=args.encoding,
    )
    classification = classify_dataset(dataset)
    summary = semantic_summary_payload(classification)

    if args.output:
        output = Path(args.output)
        if output.exists() and not args.force:
            raise SystemExit(
                f"refusing to overwrite existing semantic annotations: {output} (use --force)"
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="\n") as stream:
            for annotation in classification.annotations:
                stream.write(
                    json.dumps(
                        semantic_annotation_payload(annotation),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
                stream.write("\n")

    if args.summary:
        summary_path = Path(args.summary)
        if summary_path.exists() and not args.force:
            raise SystemExit(
                f"refusing to overwrite existing semantic summary: {summary_path} (use --force)"
            )
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    data = summary["summary"]
    policies = data["policy_counts"]
    print("Semantic Classification Analysis")
    print(f"Root:                       {dataset.root}")
    print(f"Selection:                  language={dataset.language or '*'}"
          + (f", domain={dataset.domain}" if dataset.domain else ""))
    print(f"Classifier:                 {classification.classifier_version}")
    print(f"Dataset fingerprint:        {dataset.fingerprint}")
    print(f"Classification fingerprint: {classification.fingerprint}")
    print()
    print("Translation policy")
    print(f"  Translate:                {policies.get('translate', 0)}")
    print(f"  Context required:         {policies.get('context_required', 0)}")
    print(f"  Preserve:                 {policies.get('preserve', 0)}")
    print(f"  Skip:                     {policies.get('skip', 0)}")
    print(f"  Review:                   {policies.get('review', 0)}")
    print()
    print("Semantic classes")
    print(f"{'Class':<24} {'Units':>8} {'Non-empty':>11} {'Words':>10} {'Files':>7}")
    print("-" * 66)
    for row in data["semantic_classes"]:
        print(
            f"{row['semantic_class']:<24} "
            f"{row['units']:>8} "
            f"{row['non_empty_units']:>11} "
            f"{row['words']:>10} "
            f"{row['files']:>7}"
        )
    print()
    print("Semantic-aware exact-match bound")
    print(f"  Eligible units:           {data['translation_eligible_units']}")
    print(f"  Class-scoped unique:      {data['class_scoped_unique_texts']}")
    print(
        f"  Class-scoped reusable:    {data['class_scoped_reusable_occurrences']} "
        f"({data['class_scoped_reuse_ratio'] * 100:.2f}%)"
    )
    print()
    print(f"Unknown GAME units:         {data['unknown_game_units']}")
    if data["unknown_game_files"]:
        print("Unknown GAME files:")
        for path in data["unknown_game_files"]:
            print(f"  - {path}")
    if args.output:
        print(f"Semantic annotations JSONL: {Path(args.output)}")
    if args.summary:
        print(f"Semantic summary:           {Path(args.summary)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fallout-localizer")
    sub = parser.add_subparsers(dest="command", required=True)

    parse = sub.add_parser("parse", help="Parse a loose Fallout .MSG file as JSON")
    parse.add_argument("input")
    parse.add_argument("--encoding", default="cp1252")
    parse.add_argument("--allow-duplicate-ids", action="store_true")
    parse.set_defaults(func=cmd_parse)

    rt = sub.add_parser("roundtrip", help="Parse and write a loose .MSG file")
    rt.add_argument("input")
    rt.add_argument("output")
    rt.add_argument("--encoding", default="cp1252")
    rt.add_argument("--allow-duplicate-ids", action="store_true")
    rt.set_defaults(func=cmd_roundtrip)

    dat = sub.add_parser("dat-list", help="List a Fallout DAT1/DAT2 archive")
    dat.add_argument("input")
    dat.add_argument("--format", choices=["dat1", "dat2"], default=None)
    dat.add_argument("--json", action="store_true")
    dat.set_defaults(func=cmd_dat_list)

    extract = sub.add_parser("dat-extract", help="Extract one file from a DAT archive")
    extract.add_argument("input", help="DAT archive")
    extract.add_argument("virtual_path", help="Path inside the archive")
    extract.add_argument("output", help="Destination file")
    extract.add_argument("--format", choices=["dat1", "dat2"], default=None)
    extract.add_argument("--force", action="store_true")
    extract.set_defaults(func=cmd_dat_extract)

    scan = sub.add_parser(
        "scan",
        help="Scan effective Fallout resources from configured DATs + patch directories",
    )
    scan.add_argument("root")
    scan.add_argument("--json", action="store_true")
    scan.set_defaults(func=cmd_scan)

    resolve = sub.add_parser("resolve", help="Resolve one virtual resource and show overrides")
    resolve.add_argument("root")
    resolve.add_argument("virtual_path")
    resolve.add_argument("--no-hash", action="store_true")
    resolve.add_argument("--json", action="store_true")
    resolve.set_defaults(func=cmd_resolve)

    overrides = sub.add_parser(
        "overrides",
        help="List loose patch resources and compare them with shadowed resources",
    )
    overrides.add_argument("root")
    overrides.add_argument("--extension", default=None, help="Filter, e.g. .msg")
    overrides.add_argument("--json", action="store_true")
    overrides.set_defaults(func=cmd_overrides)

    corpus = sub.add_parser(
        "corpus",
        help="Build statistics/manifest from effective MSG resources in the VFS",
    )
    corpus.add_argument("root")
    corpus.add_argument("--language", default=None, help="Filter, e.g. ENGLISH")
    corpus.add_argument("--domain", default=None, help="Filter, e.g. DIALOG or GAME")
    corpus.add_argument("--encoding", default="cp1252")
    corpus.add_argument("--include-unclassified", action="store_true")
    corpus.add_argument("--manifest", default=None, help="Write full manifest JSON to a file")
    corpus.add_argument("--force", action="store_true")
    corpus.add_argument("--json", action="store_true", help="Print full manifest JSON")
    corpus.set_defaults(func=cmd_corpus)

    dataset = sub.add_parser(
        "dataset",
        help="Build stable localization units from the effective MSG corpus",
    )
    dataset.add_argument("root")
    dataset.add_argument("--language", default=None, help="Filter, e.g. ENGLISH")
    dataset.add_argument("--domain", default=None, help="Filter, e.g. DIALOG or GAME")
    dataset.add_argument("--encoding", default="cp1252")
    dataset.add_argument("--output", default=None, help="Write localization units as JSONL")
    dataset.add_argument("--summary", default=None, help="Write dataset summary JSON")
    dataset.add_argument("--force", action="store_true")
    dataset.add_argument("--json", action="store_true", help="Print summary JSON")
    dataset.set_defaults(func=cmd_dataset)

    tm = sub.add_parser(
        "tm-analyze",
        help="Analyze exact-match Translation Memory opportunities",
    )
    tm.add_argument("root")
    tm.add_argument("--language", default="ENGLISH")
    tm.add_argument("--domain", default=None, help="Optional dataset domain filter")
    tm.add_argument("--encoding", default="cp1252")
    tm.add_argument(
        "--scope",
        choices=[scope.value for scope in TranslationMemoryScope],
        default=TranslationMemoryScope.DOMAIN.value,
        help="Grouping used for the repeated-group listing/export",
    )
    tm.add_argument("--min-count", type=int, default=2)
    tm.add_argument("--top", type=int, default=20)
    tm.add_argument("--output", default=None, help="Write repeated TM groups as JSONL")
    tm.add_argument("--force", action="store_true")
    tm.add_argument("--json", action="store_true")
    tm.set_defaults(func=cmd_tm_analyze)

    semantic = sub.add_parser(
        "semantic-analyze",
        help="Classify localization units with deterministic semantic rules",
    )
    semantic.add_argument("root")
    semantic.add_argument("--language", default="ENGLISH")
    semantic.add_argument("--domain", default=None)
    semantic.add_argument("--encoding", default="cp1252")
    semantic.add_argument("--output", default=None, help="Write semantic annotations as JSONL")
    semantic.add_argument("--summary", default=None, help="Write semantic summary JSON")
    semantic.add_argument("--force", action="store_true")
    semantic.add_argument("--json", action="store_true")
    semantic.set_defaults(func=cmd_semantic_analyze)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
