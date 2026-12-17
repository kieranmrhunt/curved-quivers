"""Compatibility imports for scripts written before the module was renamed."""

from curved_quivers import StreamplotSet, curved_quiver, interpgrid

velovect = curved_quiver

__all__ = ['curved_quiver', 'velovect', 'StreamplotSet', 'interpgrid']
