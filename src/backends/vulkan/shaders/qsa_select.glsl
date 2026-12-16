// QSA selection (qsa.comp): the attention variants built with -DQSA read entry i of query position qp's selection here.
// qp + 1 <= width: every position, entry i = position i (dense). Else the tail (positions complete * ratio .. qp), then
// the selected blocks' positions in sel order (qsa.comp MODE 5), width entries in all. sel_row: the query's sel row.
uint qsa_entries(uint qp, uint width) { return min(qp + 1u, width); }
uint qsa_position(uint i, uint qp, uint width, uint ratio, uint sel_row) {
    if (qp + 1u <= width) return i;
    const uint complete = (qp + 1u) / ratio, tail = (qp + 1u) % ratio;
    if (i < tail) return complete * ratio + i;
    const uint r = i - tail;
    return sel[sel_row + r / ratio] * ratio + r % ratio;
}
