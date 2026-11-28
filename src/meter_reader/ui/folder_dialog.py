"""Diálogo de escolha de pasta do Windows que abre numa pasta indicada (T8.6).

O diálogo de pasta da pywebview ignora a pasta inicial: o Windows abre na pasta que
ele mesmo lembra (pedido do autor: abrir sempre na última pasta usada). Este módulo
chama o mesmo diálogo do sistema (IFileOpenDialog, com FOS_PICKFOLDERS) por ctypes e
usa SetFolder, que força a pasta de abertura.

Só funciona no Windows. Qualquer falha que não seja o cancelamento levanta
FolderDialogError, e a Api volta ao diálogo da pywebview.
"""

from __future__ import annotations

import ctypes
import sys
import uuid
from ctypes import POINTER, byref, c_uint, c_void_p, c_wchar_p

FOS_NOCHANGEDIR, FOS_PICKFOLDERS, FOS_FORCEFILESYSTEM = 0x8, 0x20, 0x40
SIGDN_FILESYSPATH = 0x80058000
_CANCELLED = ctypes.c_long(0x800704C7).value  # HRESULT_FROM_WIN32(ERROR_CANCELLED)
_CLSID_FILE_OPEN_DIALOG = "DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7"
_IID_FILE_OPEN_DIALOG = "D57C7288-D4AD-4768-BE02-9D969532D960"
_IID_SHELL_ITEM = "43826D1E-E718-42EE-BC55-A1E261C37BFE"

# Posições na tabela de métodos (IUnknown, IModalWindow, IFileDialog, IShellItem)
_RELEASE, _SHOW = 2, 3
_SET_OPTIONS, _GET_OPTIONS, _SET_FOLDER, _SET_TITLE, _GET_RESULT = 9, 10, 12, 17, 20
_GET_DISPLAY_NAME = 5


class FolderDialogError(OSError):
    """O diálogo nativo não pôde ser usado; a Api usa o da pywebview."""


class _GUID(ctypes.Structure):
    _fields_ = [("data1", ctypes.c_ulong), ("data2", ctypes.c_ushort),
                ("data3", ctypes.c_ushort), ("data4", ctypes.c_ubyte * 8)]

    @classmethod
    def of(cls, text: str) -> _GUID:
        return cls.from_buffer_copy(uuid.UUID(text).bytes_le)


def _call(obj: c_void_p, index: int, *args, argtypes=()):
    """Chama o método `index` da interface COM `obj` (o HRESULT de erro vira OSError)."""
    table = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
    prototype = ctypes.WINFUNCTYPE(ctypes.HRESULT, c_void_p, *argtypes)
    return prototype(table[index])(obj, *args)


def _release(obj: c_void_p) -> None:
    if obj:
        table = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
        ctypes.WINFUNCTYPE(ctypes.c_ulong, c_void_p)(table[_RELEASE])(obj)


def pick_folder(initial: str | None, title: str, owner_title: str | None = None) -> str | None:
    """Pasta escolhida, ou None se o utilizador cancelar."""
    if sys.platform != "win32":
        raise FolderDialogError("Diálogo nativo só no Windows.")
    ole32, shell32 = ctypes.windll.ole32, ctypes.windll.shell32
    initialized = ole32.CoInitializeEx(None, 0x2) in (0, 1)  # apartamento de thread única
    dialog, folder, result = c_void_p(), c_void_p(), c_void_p()
    try:
        hr = ole32.CoCreateInstance(byref(_GUID.of(_CLSID_FILE_OPEN_DIALOG)), None, 1,
                                    byref(_GUID.of(_IID_FILE_OPEN_DIALOG)), byref(dialog))
        if hr != 0:
            raise FolderDialogError("Diálogo de pasta indisponível.")
        options = c_uint()
        _call(dialog, _GET_OPTIONS, byref(options), argtypes=(POINTER(c_uint),))
        _call(dialog, _SET_OPTIONS,
              c_uint(options.value | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_NOCHANGEDIR),
              argtypes=(c_uint,))
        _call(dialog, _SET_TITLE, c_wchar_p(title), argtypes=(c_wchar_p,))
        if initial and shell32.SHCreateItemFromParsingName(
                c_wchar_p(initial), None, byref(_GUID.of(_IID_SHELL_ITEM)), byref(folder)) == 0:
            _call(dialog, _SET_FOLDER, folder, argtypes=(c_void_p,))
        owner = ctypes.windll.user32.FindWindowW(None, owner_title) if owner_title else None
        try:
            _call(dialog, _SHOW, owner, argtypes=(c_void_p,))
        except OSError as exc:
            if getattr(exc, "winerror", None) == _CANCELLED:
                return None
            raise
        _call(dialog, _GET_RESULT, byref(result), argtypes=(POINTER(c_void_p),))
        name = c_void_p()
        _call(result, _GET_DISPLAY_NAME, c_uint(SIGDN_FILESYSPATH), byref(name),
              argtypes=(c_uint, POINTER(c_void_p)))
        try:
            return ctypes.wstring_at(name)
        finally:
            ole32.CoTaskMemFree(name)
    except FolderDialogError:
        raise
    except (OSError, ValueError, AttributeError) as exc:
        raise FolderDialogError("Falha no diálogo de pasta.") from exc
    finally:
        for obj in (result, folder, dialog):
            _release(obj)
        if initialized:
            ole32.CoUninitialize()
