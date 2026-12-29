"""Keep the archived workbench usable without importing the physics runtime."""

__all__ = ["CocktailEnv"]


def __getattr__(name):
    if name == "CocktailEnv":
        from .env import CocktailEnv

        return CocktailEnv
    raise AttributeError(name)
