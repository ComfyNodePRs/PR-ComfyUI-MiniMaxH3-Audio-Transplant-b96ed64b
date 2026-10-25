from .nodes import MiniMaxH3AudioTransplantExtension


def comfy_entrypoint():
    return MiniMaxH3AudioTransplantExtension()


__all__ = ["comfy_entrypoint"]
