namespace Backend.Dto;

public record RegisterRequest(string Username, string Password);
public record LoginRequest(string Username, string Password);
public record AuthResponse(string Token, string Username);
public record HistoryItem(int Id, string FileName, string RecognizedText, DateTime CreatedAt, bool HasImage);
