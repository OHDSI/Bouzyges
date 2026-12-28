docs := "uv run --locked --only-group docs"

# List the recipes
default:
    @just --list

# Write the configuration reference page from the JSON Schema
docs-reference:
    {{docs}} python tools/docs_config_reference.py

# Build the documentation into site/, failing on broken links
docs-build: docs-reference
    {{docs}} zensical build --strict --clean

# Preview the documentation with live reload
docs-serve: docs-reference
    {{docs}} zensical serve
