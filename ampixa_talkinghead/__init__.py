"""Talking-head video from one photo and a speech clip.

    from ampixa_talkinghead import Avatar
    avatar = Avatar("photo.jpg")
    avatar.speak("speech.wav", "out.mp4")
"""
__version__ = "0.1.0"
__all__ = ["Avatar", "device_report"]


def __getattr__(name):
    # lazy: the compositor child process imports this package and must not pay for torch
    if name == "Avatar":
        from .avatar import Avatar
        return Avatar
    if name == "device_report":
        from .renderers import device_report
        return device_report
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
