//! 40 readings of a steady signal with one fault in it.
use grand_pattern::{gc, Embedding, Room};

fn main() {
    let mut room = Room::new("engine");
    for t in 0..40 {
        // A small regular wobble, and a fault at 25.
        let wobble = f64::from(t % 3) * 0.02;
        let revs = if t == 25 { 1.5 } else { 0.3 + wobble };
        let reading = Embedding([0.7, revs, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        let surprise = room.tick(f64::from(t), 0, reading);

        // The room needs a few readings before its surprise means anything.
        if t >= 5 && surprise > 0.5 {
            println!("reading {t}: surprise {surprise:.2}");
        }
    }
    let before = room.perception_db.len();
    let report = gc(&mut room, 0.05, 0.9, 0.1);
    println!(
        "tidied {before} entries down to {} ({} merged in both lists)",
        room.perception_db.len(),
        report.merged
    );
}
