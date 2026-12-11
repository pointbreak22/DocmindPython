"""DocMind web UI, written entirely in Python with Reflex."""

from __future__ import annotations

import reflex as rx

from docmind_ui.state import MODES, SUGGESTIONS, ChatItem, Citation, Doc, Message, State

ACCEPT = {
    "application/pdf": [".pdf"],
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": [".docx"],
    "text/markdown": [".md", ".markdown"],
    "text/plain": [".txt"],
}


MODES_VAR = rx.Var.create(MODES)


# ---------------------------------------------------------------- sidebar
def upload_zone() -> rx.Component:
    return rx.vstack(
        rx.upload(
            rx.vstack(
                rx.icon("cloud-upload", size=28, color=rx.color("accent", 10)),
                rx.text("Перетащите файлы или нажмите", size="2", weight="medium"),
                rx.text("PDF · DOCX · Markdown · TXT", size="1", color_scheme="gray"),
                align="center",
                spacing="1",
            ),
            id="upload",
            multiple=True,
            accept=ACCEPT,
            border=f"1.5px dashed {rx.color('accent', 7)}",
            border_radius="var(--radius-4)",
            padding="1.25em",
            width="100%",
            cursor="pointer",
            background=rx.color("accent", 2),
            _hover={"background": rx.color("accent", 3)},
        ),
        rx.foreach(
            rx.selected_files("upload"),
            lambda f: rx.text(f, size="1", color_scheme="gray", trim="both"),
        ),
        rx.button(
            rx.cond(State.uploading, rx.spinner(size="2"), rx.icon("upload", size=16)),
            "Проиндексировать",
            on_click=State.handle_upload(rx.upload_files(upload_id="upload")),
            disabled=State.uploading,
            width="100%",
        ),
        width="100%",
        spacing="2",
    )


def document_row(doc: Doc) -> rx.Component:
    return rx.hstack(
        rx.checkbox(
            checked=State.selected.contains(doc.doc_id),
            on_change=lambda checked: State.toggle_selected(doc.doc_id, checked),
        ),
        rx.vstack(
            rx.cond(
                doc.has_file,
                rx.link(doc.title, href=doc.url, is_external=True, size="2", weight="medium"),
                rx.text(doc.title, size="2", weight="medium", trim="both"),
            ),
            rx.text(
                rx.cond(doc.pages > 0, f"{doc.pages} стр. · ", ""),
                f"{doc.chunks} фрагм. · {doc.source}",
                size="1",
                color_scheme="gray",
                trim="both",
            ),
            spacing="0",
            flex="1",
            min_width="0",
        ),
        rx.icon_button(
            rx.icon("trash-2", size=14),
            variant="ghost",
            color_scheme="red",
            size="1",
            on_click=State.delete_document(doc.doc_id),
        ),
        align="center",
        width="100%",
        padding="0.4em 0.5em",
        border_radius="var(--radius-3)",
        _hover={"background": rx.color("gray", 3)},
    )


def chat_row(c: ChatItem) -> rx.Component:
    active = c.id == State.chat_id
    return rx.hstack(
        rx.icon(
            "message-square",
            size=14,
            color=rx.cond(active, rx.color("accent", 11), rx.color("gray", 9)),
        ),
        rx.vstack(
            rx.text(c.title, size="2", weight=rx.cond(active, "bold", "medium"), truncate=True, width="100%"),
            rx.text(
                f"{c.messages} сообщ. · ",
                rx.cond(c.docs > 0, f"док.: {c.docs}", "все документы"),
                size="1",
                color_scheme="gray",
                trim="both",
            ),
            spacing="0",
            flex="1",
            min_width="0",
        ),
        rx.icon_button(
            rx.icon("trash-2", size=14),
            variant="ghost",
            color_scheme="gray",
            size="1",
            on_click=State.delete_chat(c.id).stop_propagation,
        ),
        align="center",
        width="100%",
        padding="0.4em 0.5em",
        border_radius="var(--radius-3)",
        cursor="pointer",
        background=rx.cond(active, rx.color("accent", 3), "transparent"),
        _hover={"background": rx.cond(active, rx.color("accent", 4), rx.color("gray", 3))},
        on_click=State.select_chat(c.id),
    )


def chats_section() -> rx.Component:
    return rx.vstack(
        rx.hstack(
            rx.text("Чаты", weight="bold", size="2"),
            rx.badge(State.chats.length(), variant="soft", radius="full"),
            rx.spacer(),
            rx.button(
                rx.icon("plus", size=14),
                "Новый чат",
                size="1",
                variant="soft",
                on_click=State.new_chat,
            ),
            width="100%",
            align="center",
        ),
        rx.scroll_area(
            rx.vstack(rx.foreach(State.chats, chat_row), spacing="1", width="100%"),
            type="hover",
            scrollbars="vertical",
            max_height=rx.breakpoints(initial="25vh", md="28vh"),
        ),
        width="100%",
        spacing="2",
    )


MOBILE_ONLY = rx.breakpoints(initial="flex", md="none")


def sidebar() -> rx.Component:
    return rx.vstack(
        rx.hstack(
            rx.icon("library-big", color=rx.color("accent", 10)),
            rx.heading("DocMind", size="5"),
            rx.spacer(),
            # On phones the documents panel is collapsed behind this button so the chat comes first.
            rx.button(
                rx.icon("files", size=16),
                rx.badge(State.documents.length(), variant="solid", radius="full", size="1"),
                rx.icon(rx.cond(State.panel_open, "chevron-up", "chevron-down"), size=14),
                variant="soft",
                size="2",
                on_click=State.toggle_panel,
                display=MOBILE_ONLY,
            ),
            rx.color_mode.button(variant="ghost", size="2"),
            width="100%",
            align="center",
        ),
        rx.vstack(
            sidebar_body(),
            display=rx.breakpoints(initial=rx.cond(State.panel_open, "flex", "none"), md="flex"),
            width="100%",
            flex="1",
            min_height="0",
            spacing="3",
        ),
        width=rx.breakpoints(initial="100%", md="320px"),
        min_width=rx.breakpoints(initial="auto", md="320px"),
        height=rx.breakpoints(initial="auto", md="100vh"),
        max_height=rx.breakpoints(initial="85vh", md="100vh"),
        overflow_y=rx.breakpoints(initial="auto", md="visible"),
        position=rx.breakpoints(initial="sticky", md="static"),
        top="0",
        z_index="5",
        padding=rx.breakpoints(initial="0.75em 1em", md="1.25em"),
        spacing="3",
        border_right=rx.breakpoints(initial="none", md=f"1px solid {rx.color('gray', 4)}"),
        border_bottom=rx.breakpoints(initial=f"1px solid {rx.color('gray', 4)}", md="none"),
        background=rx.color("gray", 1),
    )


def sidebar_body() -> rx.Component:
    return rx.fragment(
        chats_section(),
        rx.separator(),
        upload_zone(),
        rx.separator(),
        rx.hstack(
            rx.text("Документы", weight="bold", size="2"),
            rx.badge(State.documents.length(), variant="soft", radius="full"),
            rx.spacer(),
            rx.cond(
                State.selected.length() > 0,
                rx.tooltip(
                    rx.badge(
                        f"в чате: {State.selected.length()}",
                        rx.icon("x", size=12),
                        color_scheme="amber",
                        variant="soft",
                        cursor="pointer",
                        on_click=State.clear_selection,
                    ),
                    content="Этот чат ищет только по отмеченным документам. Нажмите, чтобы отвязать все.",
                ),
                rx.tooltip(
                    rx.badge("все", color_scheme="gray", variant="soft"),
                    content="Отметьте документы, чтобы привязать их к этому чату.",
                ),
            ),
            width="100%",
            align="center",
        ),
        rx.scroll_area(
            rx.cond(
                State.documents.length() > 0,
                rx.vstack(rx.foreach(State.documents, document_row), spacing="1", width="100%"),
                rx.text("Пока пусто. Загрузите первый файл.", size="2", color_scheme="gray"),
            ),
            type="hover",
            scrollbars="vertical",
            flex="1",
            max_height=rx.breakpoints(initial="30vh", md="none"),
        ),
        rx.separator(),
        rx.vstack(
            rx.text("Режим поиска", size="1", color_scheme="gray"),
            rx.segmented_control.root(
                *[rx.segmented_control.item(label, value=value) for value, label in MODES.items()],
                value=State.search_mode,
                on_change=State.set_search_mode,
                size="1",
                width="100%",
            ),
            rx.hstack(
                rx.text("Источников в контексте", size="1", color_scheme="gray"),
                rx.spacer(),
                rx.text(State.top_k, size="1", weight="bold"),
                width="100%",
            ),
            rx.slider(
                value=[State.top_k],
                min=1,
                max=10,
                step=1,
                on_change=State.preview_top_k,
                on_value_commit=State.set_top_k,
                size="1",
            ),
            width="100%",
            spacing="2",
        ),
        rx.hstack(
            rx.box(
                width="8px",
                height="8px",
                border_radius="50%",
                background=rx.cond(State.api_ok, rx.color("grass", 9), rx.color("red", 9)),
            ),
            rx.text(
                rx.cond(State.api_ok, State.llm_name, "API недоступен"),
                size="1",
                color_scheme="gray",
            ),
            align="center",
        ),
    )


# ---------------------------------------------------------------- chat
@rx.memo
def answer_markdown(content: rx.Var[str]) -> rx.Component:
    # A separate React component: rx.markdown calls hooks, which must not run inside a
    # conditional branch of the message foreach.
    return rx.markdown(content)


def citation_card(c: Citation) -> rx.Component:
    return rx.hover_card.root(
        rx.hover_card.trigger(
            rx.badge(
                rx.text(f"[{c.index}]", weight="bold", flex_shrink="0"),
                # min_width=0 + ellipsis keeps a long title inside the chip instead of
                # spilling over the page label next to it.
                rx.text(
                    c.title,
                    max_width="200px",
                    min_width="0",
                    overflow="hidden",
                    white_space="nowrap",
                    text_overflow="ellipsis",
                ),
                rx.cond(
                    c.page > 0,
                    rx.text(f"стр. {c.page}", color_scheme="gray", flex_shrink="0", white_space="nowrap"),
                ),
                variant="surface",
                radius="full",
                size="2",
                cursor="help",
                max_width="100%",
                overflow="hidden",
            )
        ),
        rx.hover_card.content(
            rx.vstack(
                rx.hstack(
                    rx.text(c.title, weight="bold", size="2"),
                    rx.spacer(),
                    rx.badge(f"score {c.score}", variant="soft", size="1"),
                    width="100%",
                ),
                rx.text(c.snippet, size="2", color_scheme="gray"),
                rx.hstack(
                    rx.text(c.source, size="1", color_scheme="gray", font_family="monospace"),
                    rx.spacer(),
                    rx.link(
                        rx.hstack(
                            rx.text(rx.cond(c.page > 0, f"Открыть стр. {c.page}", "Открыть файл")),
                            rx.icon("external-link", size=12),
                            spacing="1",
                            align="center",
                        ),
                        href=c.url,
                        is_external=True,
                        size="1",
                    ),
                    width="100%",
                    align="center",
                ),
                spacing="2",
            ),
            max_width="420px",
        ),
    )


def answer_actions(m: Message, i: rx.Var[int]) -> rx.Component:
    # Visibility is toggled with props, not rx.cond branches: components inside a foreach must
    # render the same hooks every time.
    return rx.hstack(
        rx.text(m.model, rx.cond(m.mode != "", f" · {m.mode}", ""), size="1", color_scheme="gray"),
        rx.spacer(),
        rx.tooltip(
            rx.icon_button(
                rx.icon("copy", size=14),
                variant="ghost",
                size="1",
                color_scheme="gray",
                on_click=State.copy_answer(m.content),
            ),
            content="Скопировать",
        ),
        rx.tooltip(
            rx.icon_button(
                rx.icon("refresh-cw", size=14),
                variant="ghost",
                size="1",
                color_scheme="gray",
                on_click=State.regenerate,
                display=rx.cond(i == State.messages.length() - 1, "inline-flex", "none"),
            ),
            content="Ответить заново (например, в другом режиме поиска)",
        ),
        width="100%",
        align="center",
        spacing="3",
        visibility=rx.cond(State.loading | (m.content == ""), "hidden", "visible"),
    )


def message_bubble(m: Message, i: rx.Var[int]) -> rx.Component:
    is_user = m.role == "user"
    return rx.box(
        rx.cond(
            is_user,
            rx.text(m.content, size="3"),
            rx.vstack(
                rx.cond(
                    m.content == "",
                    rx.hstack(rx.spinner(size="2"), rx.text("Ищу в документах…", color_scheme="gray")),
                    rx.cond(
                        m.error,
                        rx.callout(m.content, icon="triangle-alert", color_scheme="red", width="100%"),
                        answer_markdown(content=m.content),
                    ),
                ),
                rx.cond(
                    m.citations.length() > 0,
                    rx.flex(rx.foreach(m.citations, citation_card), wrap="wrap", gap="2"),
                ),
                answer_actions(m, i),
                spacing="3",
                width="100%",
            ),
        ),
        align_self=rx.cond(is_user, "flex-end", "flex-start"),
        max_width=rx.cond(is_user, "75%", "100%"),
        background=rx.cond(is_user, rx.color("accent", 9), "transparent"),
        color=rx.cond(is_user, "white", "inherit"),
        padding=rx.cond(is_user, "0.6em 1em", "0.25em 0"),
        border_radius="var(--radius-5)",
    )


def empty_state() -> rx.Component:
    return rx.vstack(
        rx.icon("sparkles", size=40, color=rx.color("accent", 9)),
        rx.heading("Спросите что-нибудь о своих документах", size="6", align="center"),
        rx.text(
            "Ответ строится только по загруженным файлам и содержит ссылки на источники.",
            color_scheme="gray",
            align="center",
        ),
        rx.flex(
            *[
                rx.button(s, variant="soft", radius="full", size="2", on_click=State.ask_suggestion(s))
                for s in SUGGESTIONS
            ],
            wrap="wrap",
            gap="2",
            justify="center",
        ),
        align="center",
        justify="center",
        spacing="4",
        height="100%",
        padding="2em",
    )


def composer() -> rx.Component:
    return rx.form(
        rx.hstack(
            rx.input(
                name="question",
                placeholder="Задайте вопрос…",
                size="3",
                radius="full",
                flex="1",
                disabled=State.loading,
                auto_focus=True,
            ),
            rx.icon_button(
                rx.cond(State.loading, rx.spinner(), rx.icon("arrow-up")),
                type="submit",
                size="3",
                radius="full",
                disabled=State.loading,
            ),
            rx.tooltip(
                rx.icon_button(
                    rx.icon("eraser"),
                    variant="ghost",
                    size="3",
                    on_click=State.clear_chat,
                    disabled=State.loading,
                ),
                content="Очистить историю этого чата",
            ),
            width="100%",
            align="center",
        ),
        on_submit=State.ask,
        reset_on_submit=True,
        width="100%",
    )


def chat() -> rx.Component:
    return rx.vstack(
        rx.cond(
            ~State.api_ok,
            rx.callout(
                "Нет связи с API. Переподключусь сам, как только он ответит "
                "(запуск: uvicorn docmind.api.main:app).",
                icon="plug-zap",
                color_scheme="red",
                width="100%",
            ),
        ),
        rx.hstack(
            rx.text(
                State.chat_title, weight="bold", size="3", truncate=True, flex="1 1 180px", min_width="0"
            ),
            rx.badge(
                rx.icon("files", size=12),
                rx.cond(
                    State.selected.length() > 0,
                    f"документов: {State.selected.length()}",
                    "все документы",
                ),
                variant="soft",
                color_scheme=rx.cond(State.selected.length() > 0, "amber", "gray"),
            ),
            rx.badge(MODES_VAR[State.search_mode], " · k=", State.top_k, variant="soft", color_scheme="gray"),
            width="100%",
            align="center",
            flex_wrap="wrap",
            row_gap="0.4em",
            padding=rx.breakpoints(initial="0.6em 1em", md="0.9em 1.5em"),
            border_bottom=f"1px solid {rx.color('gray', 4)}",
        ),
        rx.box(
            rx.cond(
                State.messages.length() > 0,
                rx.vstack(
                    rx.foreach(State.messages, lambda m, i: message_bubble(m, i)),
                    spacing="5",
                    width="100%",
                    max_width="820px",
                    margin_x="auto",
                    padding_y="1.5em",
                ),
                empty_state(),
            ),
            id="chat-scroll",
            flex="1",
            min_height="0",
            width="100%",
            overflow_y=rx.breakpoints(initial="visible", md="auto"),
            scrollbar_width="thin",
            scrollbar_color=f"{rx.color('gray', 8)} transparent",
            padding_x=rx.breakpoints(initial="1em", md="1.5em"),
        ),
        rx.box(
            composer(),
            width="100%",
            max_width="820px",
            margin_x="auto",
            padding=rx.breakpoints(initial="0.75em 1em", md="1em 1.5em 1.5em"),
            # On phones the page scrolls as a whole, so keep the input pinned to the bottom.
            position=rx.breakpoints(initial="sticky", md="static"),
            bottom="0",
            background=rx.breakpoints(initial=rx.color("gray", 1), md="transparent"),
            border_top=rx.breakpoints(initial=f"1px solid {rx.color('gray', 4)}", md="none"),
        ),
        flex="1",
        width="100%",
        min_width="0",
        height=rx.breakpoints(initial="auto", md="100vh"),
        min_height=rx.breakpoints(initial="60vh", md="0"),
        spacing="0",
    )


# Keeps the chat pinned to the newest message while an answer streams in, unless the
# user has scrolled up to read something. On phones the page itself scrolls instead.
AUTOSCROLL_JS = """
(function () {
  let stick = true;
  const box = () => document.getElementById('chat-scroll');
  const scroller = () => {
    const el = box();
    return el && getComputedStyle(el).overflowY === 'auto' ? el : document.scrollingElement;
  };
  const nearBottom = (s) => s.scrollHeight - s.scrollTop - s.clientHeight < 120;
  const toBottom = () => { const s = scroller(); s.scrollTop = s.scrollHeight; };
  window.__docmindStick = () => { stick = true; requestAnimationFrame(toBottom); };
  document.addEventListener('scroll', (e) => {
    const s = scroller();
    if (e.target === s || (s === document.scrollingElement && e.target === document)) stick = nearBottom(s);
  }, true);
  const attach = () => {
    const el = box();
    if (!el || el.__docmindObserved) return;
    el.__docmindObserved = true;
    new MutationObserver(() => { if (stick) toBottom(); })
      .observe(el, { childList: true, subtree: true, characterData: true });
  };
  setInterval(attach, 500);
})();
"""


def index() -> rx.Component:
    return rx.flex(
        rx.script(AUTOSCROLL_JS),
        sidebar(),
        chat(),
        direction=rx.breakpoints(initial="column", md="row"),
        width="100%",
        min_height="100vh",
    )


app = rx.App(
    stylesheets=["https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"],
    style={"font_family": "Inter, system-ui, sans-serif"},
)
app.add_page(index, title="DocMind · вопросы к документам", on_load=State.on_load)
