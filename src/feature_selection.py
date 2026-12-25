"""Seleksi fitur berdasarkan prioritas dan korelasi Spearman."""


def select(frame, cols):
    c = frame.corr(method="spearman").abs()
    keep = []
    for j in cols:
        if all(c.loc[j, l] < 0.8 for l in keep):
            keep.append(j)
    return "".join(keep)
