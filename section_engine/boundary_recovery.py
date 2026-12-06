"""Confirm rejected local contacts using independent, structured dash chains.

This adds no contact from a dash chain alone. No geological labels, well numbers
or reference elevations are consulted. Ordinary solid-contact thresholds stay.
"""
from __future__ import annotations

import numpy as np

from .layers import contact_is_selected

PARAMETERS = dict(max_intersection_distance_px=4., max_side_slope_difference=.12)


def recover_confirmed_dashes(contacts, dash_contacts, rejected=None):
    actions = []
    for candidate in dash_contacts:
        matches = [contact for contact in contacts
                   if contact.get('method') == 'hough_unselected'
                   and not contact_is_selected(contact)
                   and not contact.get('reference_line') and not contact.get('color_rejected')
                   and contact.get('support') == candidate.get('support') == 'bilateral'
                   and abs(contact['point_px'][1]-candidate['point_px'][1]) <= PARAMETERS['max_intersection_distance_px']
                   and abs(contact['point_px'][0]-candidate['point_px'][0]) <= PARAMETERS['max_intersection_distance_px']]
        for contact in sorted(matches, key=lambda c: abs(c['point_px'][1]-candidate['point_px'][1])):
            differences=[]
            for side in ('L','R'):
                local=[s['slope'] for s in contact.get('segments',[]) if s.get('side')==side and 'slope' in s]
                global_=[s['slope'] for s in candidate.get('segments',[]) if s.get('side')==side and 'slope' in s]
                if local and global_:differences.append(abs(float(np.median(local))-float(np.median(global_))))
            if len(differences)!=2 or max(differences)>PARAMETERS['max_side_slope_difference']:
                continue
            contact.update(selected_for_layers=True,
                           selection_basis='local_hough_and_bilateral_oriented_dash_chain',
                           dashed_evidence=candidate['dashed_evidence'])
            ids=contact.setdefault('supporting_chain_ids',[])
            if candidate['chain_id'] not in ids:ids.append(candidate['chain_id'])
            contact.setdefault('chain_id',candidate['chain_id'])
            evidence=dict(point_px=list(contact['point_px']),dash_point_px=candidate['point_px'],
                          chain_id=candidate['chain_id'],side_slope_difference=differences,
                          previous_solid_fraction=contact.get('solid_fraction'),
                          action='recover_confirmed_dash')
            contact['dash_recovery_evidence']=evidence;actions.append(evidence)
            # Historical rejection stays in diagnostics; the explicit action
            # explains why that formerly rejected candidate is now selected.
            if rejected is not None:rejected.append(dict(reason='recovered_by_dash_chain',**evidence))
            break
    return actions
