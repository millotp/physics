# Physics simulator

Particle simulation using verlet integration, running on WebGPU in the browser.

## Usage

```sh
rustup target add wasm32-unknown-unknown
cargo install trunk
trunk serve --release
```

Then open <http://127.0.0.1:8080>, or <http://127.0.0.1:8080/?bench> for the
benchmark. `cargo test --release` checks the solver without a browser.

## License

[MIT](LICENSE), except `anime.jpg`, which belongs to its artist.
