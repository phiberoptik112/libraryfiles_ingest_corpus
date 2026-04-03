#!/usr/bin/env python3
"""
PDF Corpus CLI -- Command-line interface for corpus management.

Commands:
    corpus ingest ./pdfs/ --doc-type standard
    corpus search "measurement uncertainty"
    corpus stats
    corpus files
    corpus delete-file "ASTM_E336.pdf"
    corpus reindex --model mxbai-embed-large
    corpus verify
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import click
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
console = Console()

# Default config path
DEFAULT_CONFIG = Path(__file__).parent / "config.yaml"


def get_db(config_path: Path):
    """Load CorpusDB from config."""
    from corpus.db import CorpusDB

    with open(config_path) as f:
        config = yaml.safe_load(f) or {}

    db_path = Path(config.get("db_path", "./corpus.db")).expanduser()
    return CorpusDB(db_path)


def get_service(config_path: Path):
    """Load CorpusService from config."""
    from corpus.service import CorpusService

    return CorpusService.from_config(config_path)


def get_ingester(config_path: Path, db):
    """Load CorpusIngester from config."""
    from corpus.ingest import CorpusIngester

    return CorpusIngester.from_config(config_path, db)


def _print_ingest_settings(config_path: Path, doc_type: str, incremental: bool, verbose: bool) -> None:
    """Print a settings summary panel before ingestion starts."""
    with open(config_path) as f:
        config = yaml.safe_load(f) or {}

    db_path = config.get("db_path", "./corpus.db")
    ollama = config.get("ollama", {})
    chunking = config.get("chunking", {})

    settings_table = Table(show_header=False, box=None, padding=(0, 2))
    settings_table.add_column("key", style="dim", no_wrap=True)
    settings_table.add_column("value", style="cyan")

    settings_table.add_row("database", str(db_path))
    settings_table.add_row("ollama host", ollama.get("host", "http://localhost:11434"))
    settings_table.add_row("embed model", ollama.get("model", "nomic-embed-text"))
    settings_table.add_row(
        "chunk size",
        f"{chunking.get('chunk_size', 600)} words  "
        f"(overlap {chunking.get('chunk_overlap', 80)}  "
        f"min {chunking.get('min_chunk_size', 50)})",
    )
    settings_table.add_row("doc type", doc_type)
    settings_table.add_row("incremental", "yes" if incremental else "no")
    settings_table.add_row("verbose", "yes" if verbose else "no")

    console.print(Panel(settings_table, title="[bold]Ingest Settings[/bold]", border_style="blue dim"))


@click.group()
@click.option(
    "--config",
    "-c",
    type=click.Path(exists=True, path_type=Path),
    default=DEFAULT_CONFIG,
    help="Path to config.yaml",
)
@click.pass_context
def main(ctx, config):
    """PDF Corpus - ingestion and retrieval for Engineering Hub."""
    ctx.ensure_object(dict)
    ctx.obj["config"] = config


# ------------------------------------------------------------------
# Ingest commands
# ------------------------------------------------------------------


@main.command()
@click.argument("pdf_dir", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--doc-type",
    "-t",
    default="unknown",
    help="Document type (standard, building_code, report, research)",
)
@click.option(
    "--incremental",
    "-i",
    is_flag=True,
    help="Skip files that haven't changed since last ingestion",
)
@click.option(
    "--no-progress",
    is_flag=True,
    help="Disable progress bar",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Print a status line after each page is extracted",
)
@click.pass_context
def ingest(ctx, pdf_dir: Path, doc_type: str, incremental: bool, no_progress: bool, verbose: bool):
    """Ingest PDFs from a directory into the corpus."""
    config = ctx.obj["config"]

    try:
        db = get_db(config)
        ingester = get_ingester(config, db)

        _print_ingest_settings(config, doc_type, incremental, verbose)
        console.print(f"[bold]Ingesting PDFs from[/bold] [cyan]{pdf_dir}[/cyan]")
        console.print()

        try:
            stats = ingester.ingest_directory(
                pdf_dir=pdf_dir,
                doc_type=doc_type,
                incremental=incremental,
                progress=not no_progress,
                verbose=verbose,
            )
        except KeyboardInterrupt:
            console.print()
            console.print("[yellow]Interrupted.[/yellow]  Chunks committed so far are preserved.")
            console.print("  Run [bold]corpus stats[/bold] to see what was saved.")
            db.close()
            sys.exit(130)

        console.print()
        console.print(f"[bold green]Done![/bold green]  {stats}")

        if stats.errors:
            console.print()
            console.print("[red]Errors:[/red]")
            for filename, error in stats.errors:
                console.print(f"  [dim]{filename}[/dim]: {error}")

        db.close()

    except ImportError as e:
        console.print(f"[red]Error:[/red] {e}")
        console.print(
            "\n[yellow]Install engineering_hub:[/yellow] "
            "pip install -e ../engineeringhub_controlinterface"
        )
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


# ------------------------------------------------------------------
# Search commands
# ------------------------------------------------------------------


@main.command()
@click.argument("query")
@click.option(
    "--doc-type",
    "-t",
    default=None,
    help="Filter by document type",
)
@click.option(
    "--source-file",
    "-f",
    default=None,
    help="Filter to specific source file",
)
@click.option(
    "--limit",
    "-k",
    default=5,
    help="Maximum number of results",
)
@click.option(
    "--threshold",
    default=0.40,
    help="Minimum similarity threshold (0.0-1.0)",
)
@click.pass_context
def search(
    ctx,
    query: str,
    doc_type: Optional[str],
    source_file: Optional[str],
    limit: int,
    threshold: float,
):
    """Search the corpus for relevant chunks."""
    config = ctx.obj["config"]

    try:
        service = get_service(config)

        if not service.is_available():
            console.print(
                "[yellow]Warning:[/yellow] Embedder not available. "
                "Make sure Ollama is running and model is pulled."
            )
            sys.exit(1)

        results = service.search(
            query=query,
            k=limit,
            threshold=threshold,
            doc_type=doc_type,
            source_file=source_file,
        )

        if not results:
            console.print("[yellow]No results found.[/yellow]")
            return

        console.print(f"[bold]Found {len(results)} results:[/bold]")
        console.print()

        for i, result in enumerate(results, 1):
            # Header
            source = result.source_file
            if result.page_num:
                source += f" p.{result.page_num}"
            if result.section:
                section = result.section[:50] + "..." if len(result.section) > 50 else result.section
                source += f" — {section}"

            console.print(
                f"[bold cyan]{i}. [{result.doc_type.upper()}] {source}[/bold cyan] "
                f"[dim]({result.similarity:.0%} match)[/dim]"
            )

            # Content preview
            preview = result.content[:300].replace("\n", " ")
            if len(result.content) > 300:
                preview += "..."
            console.print(f"   {preview}")
            console.print()

        service.close()

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


# ------------------------------------------------------------------
# Management commands
# ------------------------------------------------------------------


@main.command()
@click.pass_context
def stats(ctx):
    """Show corpus statistics."""
    config = ctx.obj["config"]

    try:
        db = get_db(config)
        stats = db.get_stats()

        table = Table(title="Corpus Statistics")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Total Files", str(stats.get("total_files", 0)))
        table.add_row("Total Pages", str(stats.get("total_pages", 0)))
        table.add_row("Total Chunks", str(stats.get("total_chunks", 0)))
        table.add_row("With Embedding", str(stats.get("with_embedding", 0)))
        table.add_row("Without Embedding", str(stats.get("without_embedding", 0)))

        console.print(table)

        # Document types
        by_type = stats.get("by_doc_type", {})
        if by_type:
            console.print()
            type_table = Table(title="By Document Type")
            type_table.add_column("Type", style="cyan")
            type_table.add_column("Chunks", style="green")

            for doc_type, count in sorted(by_type.items()):
                type_table.add_row(doc_type, str(count))

            console.print(type_table)

        # Model versions
        by_model = stats.get("by_model", {})
        if by_model:
            console.print()
            model_table = Table(title="By Embedding Model")
            model_table.add_column("Model", style="cyan")
            model_table.add_column("Chunks", style="green")

            for model, count in sorted(by_model.items()):
                model_table.add_row(model or "(none)", str(count))

            console.print(model_table)

        db.close()

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


@main.command()
@click.option(
    "--doc-type",
    "-t",
    default=None,
    help="Filter by document type",
)
@click.pass_context
def files(ctx, doc_type: Optional[str]):
    """List all ingested files."""
    config = ctx.obj["config"]

    try:
        db = get_db(config)
        file_list = db.list_files(doc_type=doc_type)

        if not file_list:
            console.print("[yellow]No files ingested yet.[/yellow]")
            return

        table = Table(title=f"Ingested Files ({len(file_list)} total)")
        table.add_column("File", style="cyan")
        table.add_column("Pages", style="green")
        table.add_column("Chunks", style="green")
        table.add_column("Mode", style="yellow")
        table.add_column("Ingested", style="dim")

        for f in file_list:
            table.add_row(
                f["source_file"],
                str(f.get("page_count") or "?"),
                str(f["chunk_count"]),
                f.get("extraction_mode") or "?",
                (f.get("ingested_at") or "")[:10],
            )

        console.print(table)
        db.close()

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


@main.command("delete-file")
@click.argument("source_file")
@click.option(
    "--yes",
    "-y",
    is_flag=True,
    help="Skip confirmation",
)
@click.pass_context
def delete_file(ctx, source_file: str, yes: bool):
    """Delete a file and its chunks from the corpus."""
    config = ctx.obj["config"]

    try:
        db = get_db(config)

        # Check if file exists
        existing = db.get_file_hash(source_file)
        if not existing:
            console.print(f"[yellow]File not found:[/yellow] {source_file}")
            db.close()
            return

        if not yes:
            if not click.confirm(f"Delete {source_file} and all its chunks?"):
                console.print("Cancelled.")
                db.close()
                return

        chunks_deleted = db.delete_file(source_file)
        console.print(f"[green]Deleted[/green] {source_file} ({chunks_deleted} chunks)")

        db.close()

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


# ------------------------------------------------------------------
# Maintenance commands
# ------------------------------------------------------------------


@main.command()
@click.option(
    "--model",
    "-m",
    default=None,
    help="Model to use for re-embedding",
)
@click.option(
    "--no-progress",
    is_flag=True,
    help="Disable progress bar",
)
@click.pass_context
def reindex(ctx, model: Optional[str], no_progress: bool):
    """Re-embed all chunks with a new or current model."""
    config = ctx.obj["config"]

    try:
        db = get_db(config)
        ingester = get_ingester(config, db)

        stats = db.get_stats()
        total = stats.get("total_chunks", 0)

        if total == 0:
            console.print("[yellow]No chunks to reindex.[/yellow]")
            db.close()
            return

        console.print(f"[bold]Reindexing {total} chunks[/bold]")
        if model:
            console.print(f"  Model: {model}")

        count = ingester.reindex(model=model, progress=not no_progress)

        console.print(f"[green]Done![/green] Reindexed {count} chunks")
        db.close()

    except ImportError as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


@main.command()
@click.pass_context
def verify(ctx):
    """Verify corpus integrity and report issues."""
    config = ctx.obj["config"]

    try:
        db = get_db(config)
        ingester = get_ingester(config, db)

        console.print("[bold]Verifying corpus integrity...[/bold]")

        report = ingester.verify()

        table = Table(title="Verification Report")
        table.add_column("Check", style="cyan")
        table.add_column("Status", style="green")

        # Total counts
        table.add_row("Total Files", str(report["total_files"]))
        table.add_row("Total Chunks", str(report["total_chunks"]))

        # Missing embeddings
        missing = report["missing_embeddings"]
        if missing > 0:
            table.add_row(
                "Missing Embeddings",
                f"[red]{missing}[/red]",
            )
        else:
            table.add_row("Missing Embeddings", "[green]0[/green]")

        # Orphaned files
        orphaned = report["orphaned_files"]
        if orphaned:
            table.add_row(
                "Orphaned Records",
                f"[red]{len(orphaned)}[/red]",
            )
        else:
            table.add_row("Orphaned Records", "[green]0[/green]")

        console.print(table)

        # Model versions
        models = report["model_versions"]
        if models:
            console.print()
            model_table = Table(title="Embedding Models")
            model_table.add_column("Model", style="cyan")
            model_table.add_column("Chunks", style="green")

            for model, count in sorted(models.items()):
                model_table.add_row(model or "(none)", str(count))

            console.print(model_table)

        # Orphaned details
        if orphaned:
            console.print()
            console.print("[red]Orphaned file records:[/red]")
            for item in orphaned:
                console.print(
                    f"  {item['source_file']}: "
                    f"expected {item['expected']} chunks, found {item['actual']}"
                )

        db.close()

    except ImportError as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)
    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
