import os

import reflex as rx

config = rx.Config(
    app_name="docmind_ui",
    # The DocMind API runs on :8000, so Reflex's own backend moves to :8001.
    backend_port=int(os.getenv("REFLEX_BACKEND_PORT", "8001")),
    frontend_port=int(os.getenv("REFLEX_FRONTEND_PORT", "3000")),
    api_url=os.getenv("REFLEX_API_URL", "http://localhost:8001"),
    telemetry_enabled=False,
    plugins=[
        rx.plugins.SitemapPlugin(),
        rx.plugins.RadixThemesPlugin(
            theme=rx.theme(appearance="inherit", accent_color="violet", gray_color="slate", radius="large")
        ),
    ],
)
