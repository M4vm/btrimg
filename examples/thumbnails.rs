//! Makes a thumbnail of every image given, on all cores:
//!
//! ```sh
//! cargo run --release --example thumbnails -- <output folder> <image>...
//! ```
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{env, process, thread};

use btrimg::Fit;

fn thumbnail(input: &Path, folder: &Path) -> btrimg::Result<PathBuf> {
    let name = input.file_name().unwrap_or(input.as_os_str());
    let output = folder.join(name).with_extension("jpg");
    btrimg::open(input)
        .resize(400, 400, Fit::Inside)
        .jpeg(80)
        .save(&output)?;
    Ok(output)
}

fn main() {
    let mut args = env::args_os().skip(1).map(PathBuf::from);
    let Some(folder) = args.next() else {
        eprintln!("usage: thumbnails <output folder> <image>...");
        process::exit(2);
    };
    let images: Vec<PathBuf> = args.collect();
    let next = AtomicUsize::new(0);
    let threads = thread::available_parallelism().map_or(1, |n| n.get());
    thread::scope(|scope| {
        for _ in 0..threads.min(images.len()) {
            scope.spawn(|| {
                while let Some(image) = images.get(next.fetch_add(1, Ordering::Relaxed)) {
                    match thumbnail(image, &folder) {
                        Ok(output) => println!("{}", output.display()),
                        Err(e) => eprintln!("{}: {e}", image.display()),
                    }
                }
            });
        }
    });
}
