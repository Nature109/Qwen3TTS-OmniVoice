"""Gradio GUI for the voice-design orchestrator.

A web front-end that wraps the orchestrator's REST API so users can
explore both voice-creation flows without writing curl commands:

1. **Design (zero-shot)** — type a free-form voice description and
   let Qwen3-TTS VoiceDesign invent a voice from scratch.

2. **Upload (Option E)** — upload your own reference audio and apply
   a natural-language style instruct on top of it (identity is
   preserved via the ECAPA-TDNN speaker embedding injected into
   Qwen3-TTS CustomVoice).

In both cases the user picks:

- a **bridge language** (one of the 10 Qwen3-TTS languages) — the
  language Qwen3-TTS actually speaks the sample in
- an **output mode**: either stop at the Qwen reference audio, or
  continue through OmniVoice for multilingual synthesis
- (full-pipeline only) a **target language** from any of OmniVoice's
  646 supported languages

The UI talks **only** to the orchestrator service. Set
``ORCHESTRATOR_URL`` to point at a different host.

Run locally:
    pip install -r services/gradio_ui/requirements.txt
    ORCHESTRATOR_URL=http://localhost:8000 \\
    python -m services.gradio_ui.app

Run via Docker Compose:
    docker compose -f docker/docker-compose.yml up gradio_ui
    → open http://localhost:7860
"""
from __future__ import annotations

import logging
import os

import gradio as gr

from .client import (
    OMNI_COMMON_LANGUAGES,
    OMNI_OTHER_LABEL,
    OUTPUT_FULL_PIPELINE,
    OUTPUT_QWEN_ONLY,
    QWEN_BRIDGE_LANGUAGES,
    SOURCE_DESIGN,
    SOURCE_UPLOAD,
    OrchestratorClient,
    generate,
)

logger = logging.getLogger(__name__)

ORCHESTRATOR_URL = os.environ.get(
    "ORCHESTRATOR_URL", "http://localhost:8000"
).rstrip("/")
REQUEST_TIMEOUT = float(os.environ.get("GRADIO_UI_TIMEOUT", "180"))


INTRO_MD = """\
# Voice Design Studio

Two ways to create a voice, both refinable with free-form
natural-language instructions:

- **Design (zero-shot):** describe the voice in words and let
  Qwen3-TTS invent it.
- **Upload (reference audio):** provide your own voice and apply a
  natural-language style instruct on top of it (preserves identity).

Choose whether to stop at the Qwen reference audio (10 languages)
or continue through OmniVoice for multilingual synthesis (646
languages).
"""


def build_ui() -> gr.Blocks:
    orch = OrchestratorClient(ORCHESTRATOR_URL, timeout=REQUEST_TIMEOUT)

    def _on_generate(
        source_mode,
        design_instruct,
        design_seed,
        upload_ref_audio_path,
        upload_base_instruct,
        bridge_language,
        bridge_sample_text,
        output_mode,
        target_text,
        target_language_label,
        target_language_free,
    ):
        return generate(
            orch,
            source_mode=source_mode,
            design_instruct=design_instruct,
            design_seed=design_seed,
            upload_ref_audio_path=upload_ref_audio_path,
            upload_base_instruct=upload_base_instruct,
            bridge_language=bridge_language,
            bridge_sample_text=bridge_sample_text,
            output_mode=output_mode,
            target_text=target_text,
            target_language_label=target_language_label,
            target_language_free=target_language_free,
        )

    with gr.Blocks(title="Voice Design Studio") as demo:
        gr.Markdown(INTRO_MD)

        with gr.Row():
            with gr.Column(scale=1):
                source_mode = gr.Radio(
                    choices=[SOURCE_DESIGN, SOURCE_UPLOAD],
                    value=SOURCE_DESIGN,
                    label="Source mode",
                    info="How should the voice be created?",
                )

                # ----- Design inputs ----
                with gr.Group(visible=True) as design_group:
                    design_instruct = gr.Textbox(
                        label="Design instruct",
                        placeholder=(
                            "Male, 17 years old, tenor range, "
                            "gaining confidence"
                        ),
                        lines=3,
                    )
                    design_seed = gr.Number(
                        label="Seed (optional)",
                        value=None,
                        precision=0,
                        info="Set an integer to reproduce a voice.",
                    )

                # ----- Upload inputs ----
                with gr.Group(visible=False) as upload_group:
                    upload_ref_audio = gr.Audio(
                        label="Reference audio (5–10 s, any sample rate)",
                        type="filepath",
                        sources=["upload", "microphone"],
                    )
                    upload_base_instruct = gr.Textbox(
                        label="Base instruct (optional)",
                        placeholder=(
                            "もっとハスキーに / calm narrator, "
                            "slightly faster"
                        ),
                        lines=2,
                        info=(
                            "Free-form style instruction applied on top of"
                            " the uploaded voice identity. Leave empty for"
                            " a faithful clone."
                        ),
                    )

                # ----- Common bridge settings ----
                bridge_language = gr.Dropdown(
                    choices=QWEN_BRIDGE_LANGUAGES,
                    value="English",
                    label="Bridge language (Qwen3-TTS stage)",
                    info=(
                        "Language Qwen3-TTS speaks the sample in."
                        " One of the 10 supported Qwen languages."
                    ),
                )
                bridge_sample_text = gr.Textbox(
                    label="Bridge sample text",
                    value=(
                        "Hello, this is a sample of my voice for"
                        " reference purposes."
                    ),
                    lines=2,
                    info=(
                        "Short neutral sentence Qwen3-TTS will speak to"
                        " produce the cached reference audio."
                    ),
                )

                # ----- Output pipeline ----
                output_mode = gr.Radio(
                    choices=[OUTPUT_QWEN_ONLY, OUTPUT_FULL_PIPELINE],
                    value=OUTPUT_FULL_PIPELINE,
                    label="Output mode",
                    info=(
                        "Qwen only returns the short styled reference"
                        " audio itself. Full pipeline runs OmniVoice to"
                        " synthesize any text in any of 646 languages"
                        " using that reference."
                    ),
                )

                with gr.Group(visible=True) as omni_group:
                    target_text = gr.Textbox(
                        label="Target text (OmniVoice will synthesize this)",
                        placeholder="Jambo, habari yako?",
                        lines=3,
                    )
                    target_language_label = gr.Dropdown(
                        choices=[lbl for lbl, _ in OMNI_COMMON_LANGUAGES],
                        value="English (英語)",
                        label="Target language",
                        info=(
                            "Pick from common OmniVoice languages, or"
                            f" choose '{OMNI_OTHER_LABEL}' to type any"
                            " OmniVoice language name / ISO code."
                        ),
                    )
                    target_language_free = gr.Textbox(
                        label="Target language override (if 'Other')",
                        placeholder="e.g. sw (Swahili), zu (Zulu), yo (Yoruba)",
                        visible=False,
                    )

                go_btn = gr.Button("Generate", variant="primary")

            with gr.Column(scale=1):
                status_md = gr.Markdown("Ready.")
                output_audio = gr.Audio(
                    label="Generated audio",
                    type="filepath",
                )
                session_json = gr.JSON(label="Session metadata")

        # ---- Visibility wiring --------------------------------------

        def _toggle_source(mode: str):
            return (
                gr.update(visible=mode == SOURCE_DESIGN),
                gr.update(visible=mode == SOURCE_UPLOAD),
            )

        source_mode.change(
            _toggle_source,
            inputs=source_mode,
            outputs=[design_group, upload_group],
        )

        def _toggle_output(mode: str):
            return gr.update(visible=mode != OUTPUT_QWEN_ONLY)

        output_mode.change(
            _toggle_output,
            inputs=output_mode,
            outputs=omni_group,
        )

        def _toggle_free_lang(label: str):
            return gr.update(visible=label == OMNI_OTHER_LABEL)

        target_language_label.change(
            _toggle_free_lang,
            inputs=target_language_label,
            outputs=target_language_free,
        )

        # ---- Generate button wiring ---------------------------------

        go_btn.click(
            fn=_on_generate,
            inputs=[
                source_mode,
                design_instruct,
                design_seed,
                upload_ref_audio,
                upload_base_instruct,
                bridge_language,
                bridge_sample_text,
                output_mode,
                target_text,
                target_language_label,
                target_language_free,
            ],
            outputs=[output_audio, session_json, status_md],
        )

        gr.Markdown(
            f"---\nTalking to orchestrator at `{ORCHESTRATOR_URL}`. "
            "Set `ORCHESTRATOR_URL` to point elsewhere."
        )

    return demo


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    demo = build_ui()
    host = os.environ.get("GRADIO_UI_HOST", "0.0.0.0")
    port = int(os.environ.get("GRADIO_UI_PORT", "7860"))
    demo.launch(server_name=host, server_port=port)


if __name__ == "__main__":
    main()
