"""The search page: a Gradio app over the filtered, cited search (`python -m navigator.ui` runs it locally).

- `page_logic.py`: the plain functions (filters from the controls, the search, the views, the daily limit, the
  two notices every view carries). No Gradio, no GPU: tests call it directly.
- `app.py`: draws the page and connects its controls to those functions; loads the models once.
- `__main__.py`: the command that launches it.
- `space_bundle.py`: writes the folder uploaded to the hosting Space (`--build-space`).

The same code serves the local page and the hosted page; the hosted one has no written-answer path.
"""
