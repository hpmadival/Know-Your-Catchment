"""Small UI helpers shared by the screens.

`pick` shows every choice as a clickable chip when there are only a few, so people can see all of them at a glance
(a closed drop-down hides them). Long lists stay a drop-down, with the number of choices in the label so people
know there is more inside.
"""
import streamlit as st

CHIPS_MAX = 12


def pick(label, options, key, default=None, format_func=None, where=None, help=None, chips_max=CHIPS_MAX):
    w = where or st
    options = list(options)
    if not options:
        return None
    if default is None or default not in options:
        default = options[0]
    fmt = format_func or str
    if len(options) <= chips_max:
        if key in st.session_state and st.session_state[key] not in options + [None]:
            del st.session_state[key]
        v = w.pills(label, options, default=default if key not in st.session_state else None,
                    selection_mode="single", key=key, format_func=fmt, help=help)
        if v is None:                       # clicking the chosen chip again un-selects it: keep the default
            v = default
        return v
    if key in st.session_state and st.session_state[key] not in options:
        del st.session_state[key]
    return w.selectbox(f"{label} ({len(options)} to choose from)", options,
                       index=options.index(default) if key not in st.session_state else None,
                       key=key, format_func=fmt, help=help) or default
