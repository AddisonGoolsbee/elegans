use worm::web::*;

#[test]
fn page_calls_work() {
    let s = unsafe { &mut *stage_new(1) };
    for kind in 0..3 {
        stage_place(s, kind, 1.0, 1.0);
    }
    stage_poke(s, 0);
    stage_heat(s, 0.4);
    stage_flood(s, 1);
    stage_alive(s, 0, 0);
    stage_drive(s, 5, 6.0);
    stage_step(s, 300);
    let out = unsafe { std::slice::from_raw_parts(stage_look(s), OUT) };
    assert!(out.iter().all(|x| x.is_finite()));
    assert!((out[0] - 3.0).abs() < 0.01);
}

#[test]
fn a_copy_lives_the_same_life() {
    let s = unsafe { &mut *stage_new(1) };
    stage_step(s, 200);
    let twin = unsafe { &mut *stage_copy(s) };
    let life = |s: &mut Stage| {
        stage_step(s, 300);
        unsafe { std::slice::from_raw_parts(stage_look(s), OUT) }.to_vec()
    };
    let (a, b) = (life(s), life(twin));
    assert!(a == b);
    stage_drive(twin, 5, 6.0);
    assert!(life(s) != life(twin));
    unsafe { stage_free(twin) };
}
