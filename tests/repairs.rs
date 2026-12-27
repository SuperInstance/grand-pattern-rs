use grand_pattern::*;

#[test]
fn acceleration_is_the_change_in_velocity() {
    let mut r = Room::new("r");
    let mut velocities = vec![Embedding::zero()];
    for i in 0..6 {
        r.tick(i as f64, 0, Embedding::from_value((i * i) as f64));
        let last = velocities.last().unwrap();
        let want = r.vibe.velocity.sub(last);
        assert!(r.vibe.acceleration.euclidean_dist(&want) < 1e-9, "tick {i}");
        velocities.push(r.vibe.velocity.clone());
    }
}

#[test]
fn the_books_stay_balanced() {
    let mut g = CellularGraph::new();
    for id in ["a", "b"] {
        g.add_room(Room::new(id));
    }
    g.add_edge("a", "b", 0);
    g.tick_through_graph(0.0, 0, Embedding::from_value(1.0));
    assert!(g.rooms.iter().all(Room::balance_check));
    let a = g.rooms[0].clone();
    CellularGraph::murmur(&a, &mut g.rooms[1]);
    assert!(g.rooms[1].balance_check());
    for i in 0..5 {
        g.tick_through_graph(i as f64, 0, Embedding::from_value(f64::from(i)));
    }
    gc(&mut g.rooms[1], 0.5, 0.9, 0.01);
    assert!(g.rooms[1].balance_check());
}

#[test]
fn a_nan_perception_is_not_recorded() {
    let mut r = Room::new("r");
    assert!(r.tick(0.0, 0, Embedding::from_value(f64::NAN)).is_nan());
    assert!(r.perception_db.is_empty());
    r.tick(1.0, 0, Embedding::from_value(1.0));
    assert!(r.vibe.position.norm().is_finite());
}
