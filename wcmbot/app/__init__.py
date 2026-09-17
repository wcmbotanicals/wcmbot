"""Gradio app: typed state (``state``), pure view builders
(``views``; the ad banners live in ``ads``), solve/navigation callbacks (``callbacks``),
Blocks layout (``interface``), and the ``main`` entry point.

Import stays light: ``gradio`` is only pulled in by ``interface``/``main``,
so the matching pipeline never pays for it.
"""
