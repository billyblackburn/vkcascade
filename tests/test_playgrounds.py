"""Targeted tests for vkpanel.playgrounds HTML5 Canvas widgets."""

import vkpanel as vkp


def test_interact_perceptron_html():
    w = vkp.interact_perceptron(dataset="XOR")
    html = w._repr_html_()
    assert "<canvas" in html
    assert "<script>" in html
    assert '"XOR"' in html
    assert "Auto-Train" in html


def test_interact_mlp_html():
    w = vkp.interact_mlp(dataset="Spiral", hidden=8, activation="relu")
    html = w._repr_html_()
    assert "<canvas" in html
    assert "<script>" in html
    assert '"Spiral"' in html
    assert '"relu"' in html


def test_interact_conv2d_html():
    w = vkp.interact_conv2d(preset="shirt", kernel="vert")
    html = w._repr_html_()
    assert "<canvas" in html
    assert "<script>" in html
    assert '"shirt"' in html
    assert '"vert"' in html
    assert "Apply ReLU" in html


def test_interact_attention_html():
    w = vkp.interact_attention(preset="england", causal=True)
    html = w._repr_html_()
    assert "<canvas" in html
    assert "<script>" in html
    assert '"england"' in html
    assert "Causal Mask" in html
    assert '"" +' not in html
    assert "roundRect" not in html
