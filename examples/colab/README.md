# Colab

Notebooks that run against the published `vkops` wheel on a hosted GPU, kept out
of the book because they describe a different machine.

- `advisor_t4.ipynb` — the cover's three tables on a Tesla T4 (discrete, PCIe)
  instead of a Steam Deck (unified). Open with:

  https://colab.research.google.com/github/billyblackburn/vkops/blob/main/examples/colab/advisor_t4.ipynb

What to compare: the crossover size, the round-trip cost, and whether `set_async`
helps more or less than on UMA.
