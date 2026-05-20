"""Hotkey manager — pynput for keyboard, GetAsyncKeyState for mouse."""
import ctypes
from pynput import keyboard

# Virtual key codes for mouse buttons (sent via WM_XBUTTONDOWN etc.)
VK_XBUTTON1 = 0x05  # mouse4 (back)
VK_XBUTTON2 = 0x06  # mouse5 (forward)
VK_MBUTTON = 0x04   # mouse3 (middle)


class HotkeyManager:
    MOUSE_VK = {
        "mouse4": VK_XBUTTON1,
        "mouse5": VK_XBUTTON2,
        "mouse3": VK_MBUTTON,
    }

    def __init__(self, hold_key="mouse5", toggle_key="f2", exit_key="f8"):
        self.hold_key = hold_key
        self.toggle_key = toggle_key
        self.exit_key = exit_key

        self.aim_held = False
        self.aim_toggled = False
        self.should_exit = False

        self._kb_listener = None
        self._mouse_vk = self.MOUSE_VK.get(hold_key)

    def _on_kb_press(self, key):
        try:
            k = key.char
        except AttributeError:
            return

        if k == self.toggle_key:
            self.aim_toggled = not self.aim_toggled
        elif k == self.exit_key:
            self.should_exit = True

    def start(self):
        self._kb_listener = keyboard.Listener(on_press=self._on_kb_press)
        self._kb_listener.start()

    def stop(self):
        if self._kb_listener:
            self._kb_listener.stop()

    @property
    def aiming_active(self) -> bool:
        # Poll mouse button state each frame (no hook needed)
        if self._mouse_vk is not None:
            pressed = ctypes.windll.user32.GetAsyncKeyState(self._mouse_vk) & 0x8000
            return pressed != 0 or self.aim_toggled
        return self.aim_toggled
