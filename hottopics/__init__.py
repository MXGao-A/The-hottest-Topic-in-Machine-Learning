"""Topic trends in paper titles: which topics are gaining share, and how sure can we be?"""

from .data import SyntheticCorpus, load_titles, make_synthetic_corpus
from .evaluate import match_topics, npmi_coherence, refit_bootstrap, topic_diversity
from .text import TitleVectorizer
from .topics import TopicModel, fit_topics
from .trends import default_windows, share_change, term_trends, yearly_shares

__all__ = [
    "SyntheticCorpus",
    "TitleVectorizer",
    "TopicModel",
    "default_windows",
    "fit_topics",
    "load_titles",
    "make_synthetic_corpus",
    "match_topics",
    "npmi_coherence",
    "refit_bootstrap",
    "share_change",
    "term_trends",
    "topic_diversity",
    "yearly_shares",
]
