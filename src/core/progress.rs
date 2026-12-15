//! How far a load has gone, for a server that answers while its model loads (herbert-serve's `/props` and `/health`):
//! herbert-chat's, one state per process, which the engine's load moves and the server reads.

pub use herbert_chat::progress::*;
