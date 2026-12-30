use std::process::Command;

#[test]
fn the_page_is_stamped() {
    assert!(Command::new("./stamp.sh").arg("--check").status().unwrap().success());
}

#[test]
fn the_published_brain_fits_the_simulator() {
    let info: serde_json::Value = serde_json::from_slice(&std::fs::read("docs/data/worm.json").unwrap()).unwrap();
    let stages = info["generations"].as_array().unwrap().len();
    let genes = worm::brain::Anatomy::load().start.len();
    assert_eq!(std::fs::metadata("docs/data/worm.bin").unwrap().len() as usize, 4 * stages * genes);
}
