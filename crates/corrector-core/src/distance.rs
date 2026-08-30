pub(crate) fn weighted_damerau_levenshtein(source: &str, target: &str) -> f64 {
    let source: Vec<char> = source.chars().collect();
    let target: Vec<char> = target.chars().collect();
    let width = target.len() + 1;
    let mut previous_previous = vec![0.0; width];
    let mut previous = vec![0.0; width];
    let mut current = vec![0.0; width];

    for column in 1..=target.len() {
        let preceding = (column > 1).then(|| target[column - 2]);
        previous[column] = previous[column - 1] + gap_cost(target[column - 1], preceding);
    }

    for row in 1..=source.len() {
        let deletion_previous = (row > 1).then(|| source[row - 2]);
        current[0] = previous[0] + gap_cost(source[row - 1], deletion_previous);
        for column in 1..=target.len() {
            let insertion_previous = (column > 1).then(|| target[column - 2]);
            let deletion = previous[column] + gap_cost(source[row - 1], deletion_previous);
            let insertion = current[column - 1] + gap_cost(target[column - 1], insertion_previous);
            let substitution =
                previous[column - 1] + substitution_cost(source[row - 1], target[column - 1]);
            let mut best = deletion.min(insertion).min(substitution);

            if row > 1
                && column > 1
                && source[row - 1] == target[column - 2]
                && source[row - 2] == target[column - 1]
            {
                best = best.min(previous_previous[column - 2] + 0.62);
            }
            current[column] = best;
        }
        std::mem::swap(&mut previous_previous, &mut previous);
        std::mem::swap(&mut previous, &mut current);
    }

    previous[target.len()]
}

fn gap_cost(character: char, previous: Option<char>) -> f64 {
    if character == '\'' {
        0.45
    } else if previous == Some(character) {
        0.60
    } else {
        1.0
    }
}

fn substitution_cost(left: char, right: char) -> f64 {
    if left == right {
        return 0.0;
    }
    if qwerty_adjacent(left, right) {
        return 0.76;
    }
    1.0
}

fn qwerty_adjacent(left: char, right: char) -> bool {
    let right = right.to_ascii_lowercase();
    match left.to_ascii_lowercase() {
        'q' => "wa".contains(right),
        'w' => "qeas".contains(right),
        'e' => "wrsd".contains(right),
        'r' => "etdf".contains(right),
        't' => "ryfg".contains(right),
        'y' => "tugh".contains(right),
        'u' => "yihj".contains(right),
        'i' => "uojk".contains(right),
        'o' => "ipkl".contains(right),
        'p' => "ol".contains(right),
        'a' => "qwsz".contains(right),
        's' => "weadxz".contains(right),
        'd' => "erfscx".contains(right),
        'f' => "rtgdvc".contains(right),
        'g' => "tyfhvb".contains(right),
        'h' => "yugjbn".contains(right),
        'j' => "uihknm".contains(right),
        'k' => "iojlm".contains(right),
        'l' => "opk".contains(right),
        'z' => "asx".contains(right),
        'x' => "sdcz".contains(right),
        'c' => "dfxv".contains(right),
        'v' => "fgcb".contains(right),
        'b' => "ghvn".contains(right),
        'n' => "hjbm".contains(right),
        'm' => "jkn".contains(right),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::weighted_damerau_levenshtein;

    #[test]
    fn transposition_costs_less_than_two_substitutions() {
        assert!(
            weighted_damerau_levenshtein("teh", "the") < weighted_damerau_levenshtein("teh", "ten")
        );
    }

    #[test]
    fn adjacent_keys_cost_less_than_distant_keys() {
        assert!(
            weighted_damerau_levenshtein("cat", "vat") < weighted_damerau_levenshtein("cat", "pat")
        );
    }

    #[test]
    fn repeated_letter_gap_costs_less_than_an_arbitrary_gap() {
        assert!(
            weighted_damerau_levenshtein("speling", "spelling")
                < weighted_damerau_levenshtein("smple", "simple")
        );
        assert!((weighted_damerau_levenshtein("book", "bok") - 0.60).abs() < f64::EPSILON);
        assert!((weighted_damerau_levenshtein("bok", "book") - 0.60).abs() < f64::EPSILON);
        assert!((weighted_damerau_levenshtein("dont", "don't") - 0.45).abs() < f64::EPSILON);
    }
}
