"""vkdashboards: Lightweight HoloViz Panel-style reactive dashboards for vkops."""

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
from .domain_playgrounds import (
    CosineSearchPlayground,
    DNAMotifPlayground,
    GCNPlayground,
    PointCloudPlayground,
    RegressionPlayground,
    TimeSeriesPlayground,
    interact_cosine_search,
    interact_dna_motif,
    interact_gcn,
    interact_pointcloud,
    interact_regression,
    interact_timeseries,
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
    "interact_cosine_search",
    "interact_dna_motif",
    "interact_gcn",
    "interact_mlp",
    "interact_perceptron",
    "interact_pointcloud",
    "interact_regression",
    "interact_timeseries",
    "CosineSearchPlayground",
    "DNAMotifPlayground",
    "GCNPlayground",
    "PointCloudPlayground",
    "RegressionPlayground",
    "TimeSeriesPlayground",
    "playgrounds",
    "widgets",
]

from vkops import __version__  # noqa: F401  (the distribution owns the version)
