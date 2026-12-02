"""vkpanel: Lightweight HoloViz Panel-style reactive dashboards for vkdata."""

from . import playgrounds, widgets
from .layout import BoundPane, Card, Column, Markdown, Pane, Row, Tabs, bind
from .playgrounds import (
    AttentionPlayground,
    Conv2DPlayground,
    MLPPlayground,
    PerceptronPlayground,
    interact_attention,
    interact_conv2d,
    interact_mlp,
    interact_perceptron,
)
from .widgets import Button, Checkbox, DataTable, FloatSlider, IntSlider, Select, TextInput

__all__ = [
    "AttentionPlayground",
    "BoundPane",
    "Button",
    "Card",
    "Checkbox",
    "Column",
    "Conv2DPlayground",
    "DataTable",
    "FloatSlider",
    "IntSlider",
    "MLPPlayground",
    "Markdown",
    "Pane",
    "PerceptronPlayground",
    "Row",
    "Select",
    "Tabs",
    "TextInput",
    "bind",
    "interact_attention",
    "interact_conv2d",
    "interact_mlp",
    "interact_perceptron",
    "playgrounds",
    "widgets",
]
