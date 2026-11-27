import typer

from lr_model import __version__

app = typer.Typer(help="lr-model — rozpoznawanie języka z tekstu na obrazach.")


@app.callback()
def main() -> None:
    """LR model — rozpoznawanie języka z obrazów tekstu."""


@app.command()
def version() -> None:
    """Pokaż wersję pakietu."""
    typer.echo(f"lr-model {__version__}")


if __name__ == "__main__":
    app()
