# SPDX-License-Identifier: AGPL-3.0-or-later
"""
World Knowledge Retrieval — serves facts from the corpus to personas at inference time.

Given a date + topic, returns relevant facts (news headlines, YouTube comments,
Reddit posts) that the persona would know about. The persona voice model (Sonnet)
handles dialect conversion — no pre-translation needed.
"""
