using System.Security.Claims;
using System.Text;
using Backend.Data;
using Backend.Dto;
using Backend.Models;
using Backend.Services;
using Microsoft.AspNetCore.Authentication.JwtBearer;
using Microsoft.EntityFrameworkCore;
using Microsoft.IdentityModel.Tokens;
using Microsoft.OpenApi.Models;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddCors(options =>
{
    options.AddDefaultPolicy(policy =>
        policy.AllowAnyOrigin().AllowAnyHeader().AllowAnyMethod());
});

builder.Services.AddDbContext<AppDbContext>(options =>
    options.UseMySql(
        builder.Configuration.GetConnectionString("Default"),
        new MySqlServerVersion(new Version(8, 0))));

builder.Services.AddSingleton<TokenService>();

var jwtKey = builder.Configuration["Jwt:Secret"]!;
builder.Services
    .AddAuthentication(JwtBearerDefaults.AuthenticationScheme)
    .AddJwtBearer(options =>
    {
        options.TokenValidationParameters = new TokenValidationParameters
        {
            ValidateIssuerSigningKey = true,
            IssuerSigningKey = new SymmetricSecurityKey(Encoding.UTF8.GetBytes(jwtKey)),
            ValidateIssuer = false,
            ValidateAudience = false,
        };
    });
builder.Services.AddAuthorization();

builder.Services.AddHttpClient("ml", client =>
{
    client.BaseAddress = new Uri(builder.Configuration["MlService:BaseUrl"]!);
    client.Timeout = TimeSpan.FromSeconds(60);
});

builder.Services.AddEndpointsApiExplorer();
builder.Services.AddSwaggerGen(c =>
{
    c.AddSecurityDefinition("Bearer", new OpenApiSecurityScheme
    {
        In = ParameterLocation.Header,
        Name = "Authorization",
        Type = SecuritySchemeType.Http,
        Scheme = "bearer",
        BearerFormat = "JWT",
    });
    c.AddSecurityRequirement(new OpenApiSecurityRequirement
    {
        {
            new OpenApiSecurityScheme
            {
                Reference = new OpenApiReference { Type = ReferenceType.SecurityScheme, Id = "Bearer" }
            },
            Array.Empty<string>()
        }
    });
});

var app = builder.Build();

using (var scope = app.Services.CreateScope())
{
    var db = scope.ServiceProvider.GetRequiredService<AppDbContext>();
    for (int i = 0; i < 10; i++)
    {
        try { db.Database.Migrate(); break; }
        catch { Thread.Sleep(3000); }
    }
}

app.UseSwagger();
app.UseSwaggerUI();
app.UseCors();
app.UseAuthentication();
app.UseAuthorization();

app.MapPost("/auth/register", async (RegisterRequest req, AppDbContext db, TokenService tokens) =>
{
    if (string.IsNullOrWhiteSpace(req.Username) || string.IsNullOrWhiteSpace(req.Password))
        return Results.BadRequest("Заполните все поля");

    if (await db.Users.AnyAsync(u => u.Username == req.Username))
        return Results.Conflict("Пользователь уже существует");

    var user = new User
    {
        Username = req.Username,
        PasswordHash = BCrypt.Net.BCrypt.HashPassword(req.Password),
    };
    db.Users.Add(user);
    await db.SaveChangesAsync();

    return Results.Ok(new AuthResponse(tokens.Generate(user.Username), user.Username));
})
.WithName("Register")
.WithSummary("Регистрация пользователя");

app.MapPost("/auth/login", async (LoginRequest req, AppDbContext db, TokenService tokens) =>
{
    var user = await db.Users.FirstOrDefaultAsync(u => u.Username == req.Username);
    if (user is null || !BCrypt.Net.BCrypt.Verify(req.Password, user.PasswordHash))
        return Results.Unauthorized();

    return Results.Ok(new AuthResponse(tokens.Generate(user.Username), user.Username));
})
.WithName("Login")
.WithSummary("Вход в систему");

app.MapPost("/recognize", async (IFormFile file, IHttpClientFactory factory, AppDbContext db, ClaimsPrincipal user) =>
{
    if (file is null)
        return Results.BadRequest("Поле 'file' отсутствует");

    var client = factory.CreateClient("ml");

    using var content = new MultipartFormDataContent();
    using var stream = file.OpenReadStream();
    using var streamContent = new StreamContent(stream);
    streamContent.Headers.ContentType = new System.Net.Http.Headers.MediaTypeHeaderValue(file.ContentType);
    content.Add(streamContent, "file", file.FileName);

    var response = await client.PostAsync("/recognize", content);

    if (!response.IsSuccessStatusCode)
        return Results.Problem("Ошибка ML-сервиса", statusCode: (int)response.StatusCode);

    var json = await response.Content.ReadAsStringAsync();

    var username = user.FindFirst(ClaimTypes.Name)?.Value;
    if (username is not null)
    {
        var dbUser = await db.Users.FirstOrDefaultAsync(u => u.Username == username);
        if (dbUser is not null)
        {
            var text = System.Text.Json.JsonDocument.Parse(json).RootElement.GetProperty("text").GetString() ?? "";

            var uploadsDir = Path.Combine("/app/uploads", dbUser.Id.ToString());
            Directory.CreateDirectory(uploadsDir);
            var ext = Path.GetExtension(file.FileName).ToLower();
            var savedName = $"{Guid.NewGuid()}{ext}";
            var savedPath = Path.Combine(uploadsDir, savedName);
            using (var fs = File.Create(savedPath))
            {
                file.OpenReadStream().Seek(0, SeekOrigin.Begin);
                await file.CopyToAsync(fs);
            }

            db.History.Add(new RecognitionHistory
            {
                UserId = dbUser.Id,
                FileName = file.FileName,
                RecognizedText = text,
                ImagePath = savedPath,
            });
            await db.SaveChangesAsync();
        }
    }

    return Results.Content(json, "application/json");
})
.WithName("Recognize")
.WithSummary("Распознать рукописный текст на изображении")
.RequireAuthorization()
.DisableAntiforgery();

app.MapGet("/history", async (AppDbContext db, ClaimsPrincipal user) =>
{
    var username = user.FindFirst(ClaimTypes.Name)?.Value;
    if (username is null) return Results.Unauthorized();

    var dbUser = await db.Users.FirstOrDefaultAsync(u => u.Username == username);
    if (dbUser is null) return Results.Unauthorized();

    var items = await db.History
        .Where(h => h.UserId == dbUser.Id)
        .OrderByDescending(h => h.CreatedAt)
        .Take(50)
        .Select(h => new HistoryItem(h.Id, h.FileName, h.RecognizedText, h.CreatedAt, h.ImagePath != ""))
        .ToListAsync();

    return Results.Ok(items);
})
.WithName("History")
.WithSummary("История распознавания")
.RequireAuthorization();

app.MapGet("/history/{id}/image", async (int id, AppDbContext db, ClaimsPrincipal user) =>
{
    var username = user.FindFirst(ClaimTypes.Name)?.Value;
    if (username is null) return Results.Unauthorized();

    var dbUser = await db.Users.FirstOrDefaultAsync(u => u.Username == username);
    if (dbUser is null) return Results.Unauthorized();

    var item = await db.History.FirstOrDefaultAsync(h => h.Id == id && h.UserId == dbUser.Id);
    if (item is null || string.IsNullOrEmpty(item.ImagePath) || !File.Exists(item.ImagePath))
        return Results.NotFound();

    var ext = Path.GetExtension(item.ImagePath).ToLowerInvariant();
    var mime = ext is ".png" ? "image/png" : "image/jpeg";
    return Results.File(item.ImagePath, mime);
})
.WithName("HistoryImage")
.WithSummary("Изображение из истории")
.RequireAuthorization();

app.MapDelete("/history/{id}", async (int id, AppDbContext db, ClaimsPrincipal user) =>
{
    var username = user.FindFirst(ClaimTypes.Name)?.Value;
    if (username is null) return Results.Unauthorized();

    var dbUser = await db.Users.FirstOrDefaultAsync(u => u.Username == username);
    if (dbUser is null) return Results.Unauthorized();

    var item = await db.History.FirstOrDefaultAsync(h => h.Id == id && h.UserId == dbUser.Id);
    if (item is null) return Results.NotFound();

    if (!string.IsNullOrEmpty(item.ImagePath) && File.Exists(item.ImagePath))
        File.Delete(item.ImagePath);

    db.History.Remove(item);
    await db.SaveChangesAsync();
    return Results.Ok();
})
.WithName("DeleteHistory")
.WithSummary("Удалить запись из истории")
.RequireAuthorization();

app.MapGet("/health", () => Results.Ok(new { status = "ok" }))
   .WithName("Health")
   .WithSummary("Проверка состояния сервиса");

app.Run();
